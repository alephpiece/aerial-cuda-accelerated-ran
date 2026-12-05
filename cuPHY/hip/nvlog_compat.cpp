#include <pthread.h>
#include "exit_handler.hpp"

// The BW100 standalone backend builds nvlog with fmtlog disabled.  Keep the
// public initialization ABI used by the upstream examples, while the HIP
// runner's compatibility macros route actual logging to no-ops.
pthread_t nvlog_fmtlog_init(const char*, const char*, void (*)()) { return pthread_t(-1); }
void nvlog_fmtlog_thread_init() {}
void nvlog_fmtlog_thread_init(const char*) {}
void nvlog_fmtlog_close(pthread_t) {}
exit_handler& pExitHandler = exit_handler::getInstance();
