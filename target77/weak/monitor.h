#include <nvml.h>
#include <thread>
#include <atomic>
#include <unistd.h>
#include <cstring>
nvmlDevice_t dev;
std::atomic<bool> measuring;
void sample(const char *name,int round) {
    do {
        unsigned sm,mem,p,t,count=8;
        nvmlProcessInfo_t proc[8];
        nvmlUtilization_t u;
        nvmlViolationTime_t cap{};
        CHECK(nvmlDeviceGetComputeRunningProcesses(dev,&count,proc));
        if(count>1 || (count==1 && proc[0].pid!=getpid())) exit(7);
        CHECK(nvmlDeviceGetClockInfo(dev,NVML_CLOCK_SM,&sm));
        CHECK(nvmlDeviceGetClockInfo(dev,NVML_CLOCK_MEM,&mem));
        CHECK(nvmlDeviceGetPowerUsage(dev,&p));
        CHECK(nvmlDeviceGetTemperature(dev,NVML_TEMPERATURE_GPU,&t));
        CHECK(nvmlDeviceGetUtilizationRates(dev,&u));
        int rc=nvmlDeviceGetViolationStatus(dev,NVML_PERF_POLICY_POWER,&cap);
        unsigned long long reasons=0; CHECK(nvmlDeviceGetCurrentClocksThrottleReasons(dev,&reasons));
        fprintf(stderr,"%s,%d,%u,%u,%u,%u,%u,%llu,%d,%u,%lld,%d\n",name,round,sm,mem,p,u.gpu,t,cap.violationTime,rc,count,(long long)std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now().time_since_epoch()).count(),int((reasons&4)!=0));
        usleep(12000);
    } while(measuring);
}
void boundary(const char *name,int round){
    nvmlViolationTime_t cap{};
    int rc=nvmlDeviceGetViolationStatus(dev,NVML_PERF_POLICY_POWER,&cap);
    unsigned long long reasons=0; CHECK(nvmlDeviceGetCurrentClocksThrottleReasons(dev,&reasons));
    fprintf(stderr,"cap,%s,%d,%llu,%d,%d\n",name,round,cap.violationTime,rc,int((reasons&4)!=0));
}
