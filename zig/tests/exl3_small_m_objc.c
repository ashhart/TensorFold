// Recording dispatch tests must never call the device runtime.
#include <stdlib.h>
void *sel_registerName(const char *name) { (void)name; abort(); }
void *objc_msgSend(void) { abort(); }
