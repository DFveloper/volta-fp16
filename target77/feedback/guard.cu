#include <cuda_runtime.h>
#include <nvml.h>
#include <cstdio>
#include <cstdlib>
#include <strings.h>
int main(){
 nvmlDevice_t d; nvmlPciInfo_t p; char id[32]; unsigned w,n=0;
 if(nvmlInit()||nvmlDeviceGetHandleByUUID(getenv("CUDA_VISIBLE_DEVICES"),&d)||nvmlDeviceGetPciInfo(d,&p)||nvmlDeviceGetPowerManagementLimit(d,&w)||w!=150000||nvmlDeviceGetComputeRunningProcesses(d,&n,nullptr)||n||cudaDeviceGetPCIBusId(id,32,0))return 1;
 printf("CUDA %s NVML %s %u mW\n",id,p.busId,w);
 return strcasecmp(id,p.busId+4)!=0;
}
