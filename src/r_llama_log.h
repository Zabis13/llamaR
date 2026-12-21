#pragma once

#include <stdarg.h>

// Console writes only. File streams continue to use stdio.
bool llamar_log_connect();
void llamar_log_disconnect();
void llamar_log_flush();
int llamar_log_vwrite(int diagnostic, const char * fmt, va_list args);
int llamar_log_write(int diagnostic, const char * fmt, ...);
