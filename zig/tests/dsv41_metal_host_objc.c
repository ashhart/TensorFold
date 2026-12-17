// Host checks must fail if they reach the device runtime.
#include <stdlib.h>
void *objc_getClass(const char *name) { (void)name; abort(); }
void *sel_registerName(const char *name) { (void)name; abort(); }
void objc_msgSend(void) { abort(); }
void *objc_retain(void *object) { (void)object; abort(); }
void objc_release(void *object) { (void)object; abort(); }
void *objc_autoreleasePoolPush(void) { abort(); }
void objc_autoreleasePoolPop(void *pool) { (void)pool; abort(); }
