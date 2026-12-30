#pragma once
#define NOMINMAX
#include <windows.h>
inline int sched_getcpu(){return int(GetCurrentProcessorNumber());}
