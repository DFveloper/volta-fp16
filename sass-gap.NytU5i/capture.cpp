#include <cupti.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string_view>

static CUpti_SubscriberHandle subscriber;

static void check_cupti(CUptiResult result) {
    if (result == CUPTI_SUCCESS) return;

    const char* msg = nullptr;
    cuptiGetResultString(result, &msg);

    fprintf(stderr, "CUPTI_ERROR: %s\n",
            msg ? msg : "unknown");

    fflush(stderr);
    abort();
}

static void CUPTIAPI callback(
    void *,
    CUpti_CallbackDomain domain,
    CUpti_CallbackId cbid,
    const void *payload
) {
    if (domain != CUPTI_CB_DOMAIN_RESOURCE ||
        cbid != CUPTI_CBID_RESOURCE_MODULE_LOADED)
        return;

    auto *data =
        static_cast<const CUpti_ResourceData *>(payload);

    if (!data || !data->resourceDescriptor)
        return;

    auto *module =
        static_cast<const CUpti_ModuleResourceData *>(
            data->resourceDescriptor
        );

    if (!module->pCubin || !module->cubinSize)
        return;

    std::string_view image(
        module->pCubin,
        module->cubinSize
    );

    const char* path = getenv("CAPTURE_SYMBOLS");
    if (!path) abort();

    FILE* list = fopen(path, "r");

    if (!list) {
        perror("CAPTURE_SYMBOLS");
        abort();
    }

    char symbol[8192];
    bool matched = false;

    while (fgets(symbol, sizeof(symbol), list)) {
        symbol[strcspn(symbol, "\r\n")] = '\0';

        if (*symbol &&
            image.find(symbol) != image.npos) {

            fprintf(stderr, "CAPTURE_MATCH: %s\n", symbol);
            matched = true;
        }
    }

    fclose(list);

    if (!matched) return;

    char name[128];

    snprintf(name, sizeof(name),
             "loaded-%u.cubin", module->moduleId);

    FILE* out = fopen(name, "wb");

    if (!out) {
        perror(name);
        abort();
    }

    size_t written = fwrite(
        image.data(), 1, image.size(), out
    );

    int status = fclose(out);

    if (written != image.size() || status != 0) {
        fprintf(stderr, "CAPTURE_WRITE_FAILED\n");
        abort();
    }

    fprintf(stderr,
        "CAPTURE_SAVED: %s bytes=%zu\n",
        name, written
    );

    fflush(stderr);
}

__attribute__((constructor))
static void start() {
    if (!getenv("CAPTURE_SYMBOLS")) return;

    check_cupti(
        cuptiSubscribe(
            &subscriber, callback, nullptr
        )
    );

    check_cupti(
        cuptiEnableCallback(
            1, subscriber,
            CUPTI_CB_DOMAIN_RESOURCE,
            CUPTI_CBID_RESOURCE_MODULE_LOADED
        )
    );

    fprintf(stderr, "CAPTURE_SUBSCRIBED\n");
    fflush(stderr);
}
