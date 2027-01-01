#include "adapter.hpp"
#include <SPERR_C_API.h>
#include "../native/sperr_chunks.hpp"
const char*codec_name(){return "SPERR";}
Blob compress_api(const float*data,Shape s,double eps){
 const size_t threads=lfcb::sperr_threads();
 const auto chunks=lfcb::sperr_chunks(s.x,s.y,s.z,threads);
 void*p=nullptr;size_t bytes=0;
 int rc=C_API::sperr_comp_3d(data,1,s.x,s.y,s.z,chunks[0],chunks[1],chunks[2],3,eps,threads,&p,&bytes);
 require(rc==0,"SPERR compression failed");return Blob(p,bytes);
}
Blob decompress_api(const Blob&b,Shape expected){
 void*p=nullptr;size_t x=0,y=0,z=0;
 int rc=C_API::sperr_decomp_3d(b.data,b.bytes,1,lfcb::sperr_threads(),&x,&y,&z,&p);
 require(rc==0&&x==expected.x&&y==expected.y&&z==expected.z,"SPERR decode/shape failed");return Blob(p,x*y*z*sizeof(float));
}
