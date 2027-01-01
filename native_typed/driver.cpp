#include "adapter.hpp"
#include "../native/sperr_chunks.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <vector>
#include <sched.h>

using Clock=std::chrono::steady_clock;
int main(int argc,char**argv){
 try {
  require(argc>=8,"usage: binary input z y x repetitions warmups alpha [alpha ...]");
  const Shape shape{std::stoull(argv[2]),std::stoull(argv[3]),std::stoull(argv[4])};
  const int reps=std::stoi(argv[5]), warmups=std::stoi(argv[6]);
  require(shape.x>0&&shape.y>0&&shape.z>0&&reps>0&&warmups>=0,"invalid dimensions or repetitions");
  const size_t n=shape.count(), raw_bytes=n*sizeof(Scalar);
  std::ifstream file(argv[1],std::ios::binary|std::ios::ate);
  require(bool(file),"cannot open input file");
  require(size_t(file.tellg())==raw_bytes,"input byte count does not match shape");
  std::vector<Scalar> input(n);file.seekg(0);file.read((char*)input.data(),raw_bytes);
  require(bool(file),"input read failed");
  double lo=std::numeric_limits<double>::infinity(),hi=-lo;
  for(Scalar v:input){require(std::isfinite(v),"non-finite input");lo=std::min(lo,double(v));hi=std::max(hi,double(v));}
  const double range=hi-lo;require(range>0&&std::isfinite(range),"invalid or zero field range");
  const bool sperr = std::string(codec_name()) == "SPERR";
  const size_t threads = sperr ? lfcb::sperr_threads() : 1;
  require(shape.z > 1 || threads == 1, "SPERR 2D has no OpenMP API");
  std::string chunks = "null";
  if (sperr && shape.z > 1) {
   const auto c = lfcb::sperr_chunks(shape.x, shape.y, shape.z, threads);
   chunks = "[" + std::to_string(c[0]) + "," + std::to_string(c[1]) + "," + std::to_string(c[2]) + "]";
   std::cerr << "SPERR --omp " << threads << " --chunks " << c[0] << " " << c[1] << " " << c[2] << "\n";
  }
  std::cout<<std::setprecision(17);
  for(int k=7;k<argc;k++){
   const double alpha=std::stod(argv[k]), bound=range*alpha;
   require(alpha>0&&std::isfinite(bound)&&bound>0,"invalid bound");
   for(int r=-warmups;r<reps;r++){
    std::vector<Scalar> work(input); // outside the measured API call
    const auto c0=Clock::now(); auto encoded=compress_api(work.data(),shape,bound); const auto c1=Clock::now();
    require(encoded.data&&encoded.bytes,"empty compressed output");
    const bool input_modified=std::memcmp(work.data(),input.data(),raw_bytes)!=0;
    const auto d0=Clock::now(); auto decoded=decompress_api(encoded,shape); const auto d1=Clock::now();
    require(decoded.data&&decoded.bytes==raw_bytes,"decoded byte count mismatch");
    const Scalar* reconstructed=(const Scalar*)decoded.data;
    long double sumsq=0,bias=0;double max_error=0;size_t violations=0,nonfinite=0;
    for(size_t i=0;i<n;i++){
     if(!std::isfinite(reconstructed[i])){nonfinite++;continue;}
     const double e=double(reconstructed[i])-double(input[i]);
     max_error=std::max(max_error,double(std::abs(e)));sumsq+=(long double)e*e;bias+=e;
     if(std::abs(e)>bound)violations++;
    }
    const double rmse=std::sqrt(double(sumsq/n));
    const double csec=std::chrono::duration<double>(c1-c0).count(),dsec=std::chrono::duration<double>(d1-d0).count();
    // Optional reconstruction export for a separate, untimed quality pass.
    if (r >= 0) {
     if (const char* prefix = std::getenv("LFCB_RECONSTRUCTION_PREFIX")) {
      std::ofstream out(std::string(prefix)+"."+std::to_string(k-7)+"."+std::to_string(r+1)+".bin",std::ios::binary);
      out.write(static_cast<const char*>(decoded.data),raw_bytes);
      out.close();
      require(bool(out),"reconstruction export failed");
     }
    }
    std::cout<<"LFCB_RESULT {\"schema_version\":1,\"codec\":\""<<codec_name()<<"\",\"alpha\":"<<alpha
     <<",\"dtype\":\""<<scalar_name()<<"\",\"absolute_bound\":"<<bound<<",\"effective_bound\":"<<bound<<",\"range\":"<<range<<",\"min\":"<<lo<<",\"max\":"<<hi
     <<",\"warmup\":"<<(r<0?"true":"false")<<",\"repeat\":"<<(r+1)<<",\"elements\":"<<n
     <<",\"original_bytes\":"<<raw_bytes<<",\"compressed_bytes\":"<<encoded.bytes
     <<",\"ratio\":"<<double(raw_bytes)/encoded.bytes<<",\"bits_per_value\":"<<8.0*encoded.bytes/n
     <<",\"compress_seconds\":"<<csec<<",\"decompress_seconds\":"<<dsec
     <<",\"compress_MB_s\":"<<raw_bytes/1e6/csec<<",\"decompress_MB_s\":"<<raw_bytes/1e6/dsec
     <<",\"threads\":"<<threads<<",\"chunks\":"<<chunks<<",\"max_error_ratio\":"<<max_error/bound
     <<",\"max_abs_error\":"<<max_error<<",\"rmse\":"<<rmse<<",\"nrmse\":"<<rmse/range
     <<",\"psnr_db\":";
    if(rmse>0)std::cout<<20*(std::log10(range)-std::log10(rmse));else std::cout<<"null";
    std::cout<<",\"mean_error\":"<<double(bias/n)<<",\"violations\":"<<violations<<",\"nonfinite\":"<<nonfinite
     <<",\"cpu\":"<<sched_getcpu()<<",\"encoder_modified_working_copy\":"<<(input_modified?"true":"false")<<",\"status\":\""<<(nonfinite?"nonfinite":violations?"violation":"ok")<<"\"}"<<std::endl;
   }
  }
  return 0;
 }catch(const std::exception&e){std::cerr<<"LFCB_ERROR "<<e.what()<<std::endl;return 2;}
}
