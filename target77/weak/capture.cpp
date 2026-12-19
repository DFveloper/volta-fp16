#include <cupti.h>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <string_view>
#include <vector>

static std::vector<std::string> &symbols_ref(){static std::vector<std::string> v;return v;}
#define symbols symbols_ref()
static CUpti_SubscriberHandle subscriber;

static void CUPTIAPI callback(
    void *,
    CUpti_CallbackDomain,
    CUpti_CallbackId,
    const void *payload
) {
    auto *data =
        static_cast<const CUpti_ResourceData *>(payload);

    auto *module =
        static_cast<const CUpti_ModuleResourceData *>(
            data->resourceDescriptor
        );

    if (!module || !module->pCubin ||
        !module->cubinSize) return;

    std::string_view image(
        module->pCubin,
        module->cubinSize
    );

    bool matched = false;

    for (const auto &s : symbols) {
        if (image.find(s) != image.npos) {
            matched = true;
            break;
        }
    }

    if (!matched) return;

    char name[128];

    snprintf(
        name,sizeof(name),
        "loaded-%u.cubin",
        module->moduleId
    );

    if (auto *f = fopen(name,"wb")) {
        fwrite(
            image.data(),1,image.size(),f
        );
        fclose(f);
    }
}

__attribute__((constructor))
static void start() {
    const char *path = getenv("CAPTURE_SYMBOLS");
    if (!path) return;

    std::ifstream in(path);
    std::string s;

    while (std::getline(in,s))
        if (!s.empty()) symbols.push_back(s);

    if (cuptiSubscribe(
        &subscriber,callback,nullptr
    ) == CUPTI_SUCCESS) {
        cuptiEnableCallback(
            1,subscriber,
            CUPTI_CB_DOMAIN_RESOURCE,
            CUPTI_CBID_RESOURCE_MODULE_LOADED
        );
    }
}
