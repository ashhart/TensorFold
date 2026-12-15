// The Objective-C entry points the Metal wrapper calls, forwarded to a host test recorder; never built on macOS.
#include <stdint.h>
extern uintptr_t tf_fake_objc_send(void* self, const char* sel, uintptr_t a, uintptr_t b, uintptr_t c, uintptr_t d);
extern void tf_fake_objc_release(void* obj);
void* objc_getClass(const char* name) { return (void*)name; }
void* sel_registerName(const char* name) { return (void*)name; }
uintptr_t objc_msgSend(void* self, void* sel, uintptr_t a, uintptr_t b, uintptr_t c, uintptr_t d) {
  return tf_fake_objc_send(self, (const char*)sel, a, b, c, d);
}
void* objc_retain(void* obj) { return obj; }
void objc_release(void* obj) { tf_fake_objc_release(obj); }
void* objc_autoreleasePoolPush(void) { return 0; }
void objc_autoreleasePoolPop(void* pool) { (void)pool; }
