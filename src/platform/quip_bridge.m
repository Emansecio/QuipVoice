#if !__has_feature(objc_arc)
#error "quip_bridge.m requires -fobjc-arc"
#endif

#import <AVFoundation/AVFoundation.h>
#import <ApplicationServices/ApplicationServices.h>
#import <AudioToolbox/AudioToolbox.h>
#import <Carbon/Carbon.h>
#import <Cocoa/Cocoa.h>
#import <CoreAudio/CoreAudio.h>
#import <ImageIO/ImageIO.h>
#import <objc/runtime.h>

#include <dispatch/dispatch.h>
#include <errno.h>
#include <fcntl.h>
#include <mach/mach.h>
#include <malloc/malloc.h>
#include <math.h>
#include <os/lock.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/sysctl.h>
#include <sys/time.h>
#include <time.h>
#include <unistd.h>
#include <zlib.h>

#include "quip_bridge.h"
#include "tinyasr.h"
#include "tinylid.h"

// ---------------------------------------------------------------------------
// Utility helpers
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// Zero-fragmentation mmap + bounded scratch pool for libtinyasr (Rust staticlib)
// Reclaims 100% of multi-page tensor/session memory on hibernate (macOS xzone malloc retains slabs).
// ---------------------------------------------------------------------------

#define QUIP_RUST_MMAP_THRESHOLD 16384UL
#define QUIP_MMAP_CACHE_CAP      192
#define QUIP_WEIGHT_SLOT_CAP     1024

typedef struct {
    void  *ptr;
    size_t len;
} QuipMmapSlot;

typedef struct {
    void  *ptr;
    size_t len;
    off_t  file_off;
    BOOL   frozen;
} QuipWeightSlot;

static os_unfair_lock g_rust_mmap_lock = OS_UNFAIR_LOCK_INIT;
static QuipMmapSlot   g_rust_mmap_cache[QUIP_MMAP_CACHE_CAP];
static uint32_t       g_rust_mmap_count = 0;

// Clean file-backed PROT_READ arena for immutable model weights (0 MB dirty phys_footprint + ~2 ms standby wake).
static BOOL           g_capturing_weights = NO;
static QuipWeightSlot g_weight_slots[QUIP_WEIGHT_SLOT_CAP];
static uint32_t       g_weight_slot_count = 0;
static uintptr_t      g_weights_min_addr = UINTPTR_MAX;
static uintptr_t      g_weights_max_addr = 0;
static int            g_weight_arena_fd = -1;
static off_t          g_weight_arena_size = 0;

static inline size_t quip_round_page16k(size_t n) {
    return (n + 16383UL) & ~16383UL;
}

static void quip_rust_trim_mmap_cache(size_t max_keep_bytes) {
    QuipMmapSlot evict[QUIP_MMAP_CACHE_CAP];
    QuipMmapSlot keep[QUIP_MMAP_CACHE_CAP];
    uint32_t evict_n = 0;
    uint32_t keep_n = 0;

    os_unfair_lock_lock(&g_rust_mmap_lock);
    size_t kept = 0;
    // Walk newest-first into disjoint stack arrays so in-place slots are never overwritten.
    for (int i = (int)g_rust_mmap_count - 1; i >= 0; i--) {
        if (kept + g_rust_mmap_cache[i].len <= max_keep_bytes) {
            kept += g_rust_mmap_cache[i].len;
            keep[keep_n++] = g_rust_mmap_cache[i];
        } else {
            evict[evict_n++] = g_rust_mmap_cache[i];
        }
    }
    for (uint32_t k = 0; k < keep_n; k++) {
        g_rust_mmap_cache[k] = keep[keep_n - 1u - k];
    }
    g_rust_mmap_count = keep_n;
    os_unfair_lock_unlock(&g_rust_mmap_lock);

    for (uint32_t i = 0; i < evict_n; i++) {
        munmap(evict[i].ptr, evict[i].len);
    }
}

static uint8_t *quip_rust_alloc_impl(size_t size, size_t align, BOOL zeroed) {
    if (size == 0) return (uint8_t *)(uintptr_t)(align > 0 ? align : 1UL);
    if (size >= QUIP_RUST_MMAP_THRESHOLD && align <= 16384UL) {
        size_t len = quip_round_page16k(size);
        void *hit = NULL;
        os_unfair_lock_lock(&g_rust_mmap_lock);
        for (int i = (int)g_rust_mmap_count - 1; i >= 0; i--) {
            if (g_rust_mmap_cache[i].len == len) {
                hit = g_rust_mmap_cache[i].ptr;
                g_rust_mmap_cache[i] = g_rust_mmap_cache[--g_rust_mmap_count];
                break;
            }
        }
        os_unfair_lock_unlock(&g_rust_mmap_lock);
        void *p = hit;
        if (p) {
            if (zeroed) memset(p, 0, size);
        } else {
            p = mmap(NULL, len, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
            if (p == MAP_FAILED) return NULL;
        }
        os_unfair_lock_lock(&g_rust_mmap_lock);
        if (g_capturing_weights && g_weight_slot_count < QUIP_WEIGHT_SLOT_CAP) {
            g_weight_slots[g_weight_slot_count++] = (QuipWeightSlot){
                .ptr = p, .len = len, .file_off = 0, .frozen = NO
            };
            uintptr_t lo = (uintptr_t)p;
            uintptr_t hi = lo + len;
            if (lo < g_weights_min_addr) g_weights_min_addr = lo;
            if (hi > g_weights_max_addr) g_weights_max_addr = hi;
        }
        os_unfair_lock_unlock(&g_rust_mmap_lock);
        return (uint8_t *)p;
    }
    if (align <= 16UL) {
        return (uint8_t *)(zeroed ? calloc(1, size) : malloc(size));
    }
    void *p = NULL;
    size_t eff_align = align < sizeof(void *) ? sizeof(void *) : align;
    if (posix_memalign(&p, eff_align, size) != 0) return NULL;
    if (p && zeroed) memset(p, 0, size);
    return (uint8_t *)p;
}

static void quip_rust_dealloc_impl(uint8_t *ptr, size_t size, size_t align) {
    if (!ptr || size == 0) return;
    if (size >= QUIP_RUST_MMAP_THRESHOLD && align <= 16384UL) {
        size_t len = quip_round_page16k(size);
        uintptr_t addr = (uintptr_t)ptr;
        void *evict_ptr = NULL;
        size_t evict_len = 0;

        os_unfair_lock_lock(&g_rust_mmap_lock);
        BOOL was_frozen = NO;
        if (g_weight_slot_count > 0 && addr >= g_weights_min_addr && addr < g_weights_max_addr) {
            for (uint32_t i = 0; i < g_weight_slot_count; i++) {
                if (g_weight_slots[i].ptr == ptr) {
                    was_frozen = g_weight_slots[i].frozen;
                    g_weight_slots[i] = g_weight_slots[--g_weight_slot_count];
                    if (g_weight_slot_count == 0) {
                        g_weights_min_addr = UINTPTR_MAX;
                        g_weights_max_addr = 0;
                    }
                    break;
                }
            }
        }
        // Never recycle PROT_READ frozen weight mappings into the writable scratch pool.
        if (!was_frozen && len <= (4UL * 1024UL * 1024UL)) {
            if (g_rust_mmap_count < QUIP_MMAP_CACHE_CAP) {
                g_rust_mmap_cache[g_rust_mmap_count++] = (QuipMmapSlot){ .ptr = ptr, .len = len };
                ptr = NULL;
            } else {
                evict_ptr = g_rust_mmap_cache[0].ptr;
                evict_len = g_rust_mmap_cache[0].len;
                memmove(&g_rust_mmap_cache[0], &g_rust_mmap_cache[1], (QUIP_MMAP_CACHE_CAP - 1) * sizeof(QuipMmapSlot));
                g_rust_mmap_cache[QUIP_MMAP_CACHE_CAP - 1] = (QuipMmapSlot){ .ptr = ptr, .len = len };
                ptr = NULL;
            }
        }
        os_unfair_lock_unlock(&g_rust_mmap_lock);

        if (evict_ptr) munmap(evict_ptr, evict_len);
        if (ptr) munmap(ptr, len);
        return;
    }
    free(ptr);
}

static BOOL quip_pwrite_all(int fd, const uint8_t *buf, size_t len, off_t off) {
    size_t done = 0;
    while (done < len) {
        ssize_t n = pwrite(fd, buf + done, len - done, off + (off_t)done);
        if (n < 0) {
            if (errno == EINTR) continue;
            return NO;
        }
        if (n == 0) return NO;
        done += (size_t)n;
    }
    return YES;
}

static BOOL quip_freeze_captured_weights(void) {
    QuipWeightSlot pending[QUIP_WEIGHT_SLOT_CAP];
    uint32_t pending_n = 0;

    os_unfair_lock_lock(&g_rust_mmap_lock);
    g_capturing_weights = NO;
    for (uint32_t i = 0; i < g_weight_slot_count; i++) {
        if (!g_weight_slots[i].frozen) {
            pending[pending_n++] = g_weight_slots[i];
        }
    }
    uint32_t total_slots = g_weight_slot_count;
    os_unfair_lock_unlock(&g_rust_mmap_lock);

    if (total_slots == 0) return NO;
    if (pending_n == 0) return YES;

    if (g_weight_arena_fd < 0) {
        NSString *tmpDir = NSTemporaryDirectory() ?: @"/tmp";
        NSString *pattern = [tmpDir stringByAppendingPathComponent:@"quip_weights_XXXXXX"];
        const char *cpat = pattern.fileSystemRepresentation;
        size_t plen = strlen(cpat);
        char *tmpl = (char *)malloc(plen + 1);
        if (!tmpl) return NO;
        memcpy(tmpl, cpat, plen + 1);
        g_weight_arena_fd = mkstemp(tmpl);
        if (g_weight_arena_fd >= 0) {
            // Unlink immediately so 0 temporary bytes can ever outlive the process even on SIGKILL.
            unlink(tmpl);
            fcntl(g_weight_arena_fd, F_RDAHEAD, 1);
            g_weight_arena_size = 0;
        }
        free(tmpl);
        if (g_weight_arena_fd < 0) return NO;
    }

    BOOL all_ok = YES;
    for (uint32_t i = 0; i < pending_n; i++) {
        void *ptr = pending[i].ptr;
        size_t len = pending[i].len;
        off_t off = g_weight_arena_size;
        if (!quip_pwrite_all(g_weight_arena_fd, (const uint8_t *)ptr, len, off)) {
            all_ok = NO;
            break;
        }
        void *mapped = mmap(ptr, len, PROT_READ, MAP_FIXED | MAP_PRIVATE, g_weight_arena_fd, off);
        if (mapped == MAP_FAILED) {
            all_ok = NO;
            break;
        }
        g_weight_arena_size += (off_t)len;
        os_unfair_lock_lock(&g_rust_mmap_lock);
        for (uint32_t k = 0; k < g_weight_slot_count; k++) {
            if (g_weight_slots[k].ptr == ptr) {
                g_weight_slots[k].file_off = off;
                g_weight_slots[k].frozen = YES;
                break;
            }
        }
        os_unfair_lock_unlock(&g_rust_mmap_lock);
    }
    return all_ok;
}

static void quip_advise_frozen_weights(int advice, BOOL prefetch_fd) {
    if (prefetch_fd && g_weight_arena_fd >= 0 && g_weight_arena_size > 0) {
        off_t rem = g_weight_arena_size;
        off_t pos = 0;
        while (rem > 0) {
            int chunk = rem > 0x40000000LL ? 0x40000000 : (int)rem;
            struct radvisory ra = { .ra_offset = pos, .ra_count = chunk };
            fcntl(g_weight_arena_fd, F_RDADVISE, &ra);
            pos += chunk;
            rem -= chunk;
        }
    }
    QuipWeightSlot snap[QUIP_WEIGHT_SLOT_CAP];
    uint32_t n = 0;
    os_unfair_lock_lock(&g_rust_mmap_lock);
    for (uint32_t i = 0; i < g_weight_slot_count; i++) {
        if (g_weight_slots[i].frozen) {
            snap[n++] = g_weight_slots[i];
        }
    }
    os_unfair_lock_unlock(&g_rust_mmap_lock);

    for (uint32_t i = 0; i < n; i++) {
        madvise(snap[i].ptr, snap[i].len, advice);
    }
}

static void quip_prefetch_file_async(const char *path) {
    if (!path || path[0] == '\0') return;
    int fd = open(path, O_RDONLY);
    if (fd < 0) return;
    struct stat st;
    if (fstat(fd, &st) == 0 && st.st_size > 0) {
        fcntl(fd, F_RDAHEAD, 1);
        int count = st.st_size > 0x40000000LL ? 0x40000000 : (int)st.st_size;
        struct radvisory ra = { .ra_offset = 0, .ra_count = count };
        fcntl(fd, F_RDADVISE, &ra);
    }
    close(fd);
}

uint8_t *quip_rust_shim_alloc(size_t size, size_t align)
    __asm__("__RNvCs5fGHjzWXRav_7___rustc12___rust_alloc");
uint8_t *quip_rust_shim_alloc(size_t size, size_t align) {
    return quip_rust_alloc_impl(size, align, NO);
}

uint8_t *quip_rust_shim_alloc_zeroed(size_t size, size_t align)
    __asm__("__RNvCs5fGHjzWXRav_7___rustc19___rust_alloc_zeroed");
uint8_t *quip_rust_shim_alloc_zeroed(size_t size, size_t align) {
    return quip_rust_alloc_impl(size, align, YES);
}

void quip_rust_shim_dealloc(uint8_t *ptr, size_t size, size_t align)
    __asm__("__RNvCs5fGHjzWXRav_7___rustc14___rust_dealloc");
void quip_rust_shim_dealloc(uint8_t *ptr, size_t size, size_t align) {
    quip_rust_dealloc_impl(ptr, size, align);
}

uint8_t *quip_rust_shim_realloc(uint8_t *ptr, size_t old_size, size_t align, size_t new_size)
    __asm__("__RNvCs5fGHjzWXRav_7___rustc14___rust_realloc");
uint8_t *quip_rust_shim_realloc(uint8_t *ptr, size_t old_size, size_t align, size_t new_size) {
    BOOL old_mm = (old_size >= QUIP_RUST_MMAP_THRESHOLD && align <= 16384UL);
    BOOL new_mm = (new_size >= QUIP_RUST_MMAP_THRESHOLD && align <= 16384UL);
    if (old_mm && new_mm && quip_round_page16k(old_size) == quip_round_page16k(new_size)) {
        return ptr;
    }
    if (!old_mm && !new_mm && align <= 16UL && old_size > 0 && new_size > 0) {
        return (uint8_t *)realloc(ptr, new_size);
    }
    uint8_t *np = quip_rust_alloc_impl(new_size, align, NO);
    if (!np) return NULL;
    size_t copy_n = old_size < new_size ? old_size : new_size;
    if (copy_n > 0 && ptr) memcpy(np, ptr, copy_n);
    quip_rust_dealloc_impl(ptr, old_size, align);
    return np;
}

void quip_rust_shim_marker(void)
    __asm__("__RNvCs5fGHjzWXRav_7___rustc35___rust_no_alloc_shim_is_unstable_v2");
void quip_rust_shim_marker(void) {}

// ---------------------------------------------------------------------------
// Lightweight file logger (~/Library/Logs/QuipVoice.log) for live diagnostics
// ---------------------------------------------------------------------------

static os_unfair_lock g_log_lock = OS_UNFAIR_LOCK_INIT;
static FILE *g_log_file = NULL;

static void quip_log(const char *fmt, ...) {
    char msg[512];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(msg, sizeof(msg), fmt, ap);
    va_end(ap);

    struct timeval tv;
    gettimeofday(&tv, NULL);
    struct tm tm_now;
    localtime_r(&tv.tv_sec, &tm_now);

    os_unfair_lock_lock(&g_log_lock);
    if (!g_log_file) {
        NSString *logDir = [NSHomeDirectory() stringByAppendingPathComponent:@"Library/Logs"];
        [[NSFileManager defaultManager] createDirectoryAtPath:logDir withIntermediateDirectories:YES attributes:nil error:nil];
        NSString *logPath = [logDir stringByAppendingPathComponent:@"QuipVoice.log"];
        g_log_file = fopen(logPath.fileSystemRepresentation, "w");
        if (g_log_file) {
            setvbuf(g_log_file, NULL, _IOLBF, 4096);
        }
    }
    if (g_log_file) {
        fprintf(g_log_file, "[%02d:%02d:%02d.%03d] %s\n",
                tm_now.tm_hour, tm_now.tm_min, tm_now.tm_sec, (int)(tv.tv_usec / 1000), msg);
    }
    os_unfair_lock_unlock(&g_log_lock);
}

static double quip_monotonic_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static int64_t quip_wall_ms(void) {
    struct timeval tv;
    gettimeofday(&tv, NULL);
    return (int64_t)tv.tv_sec * 1000LL + (int64_t)(tv.tv_usec / 1000);
}

static NSString *quip_nsstring(const uint8_t *bytes, size_t len) {
    if (!bytes || len == 0) return @"";
    NSString *s = [[NSString alloc] initWithBytes:bytes length:len encoding:NSUTF8StringEncoding];
    return s ?: @"";
}

static int32_t quip_copy_nsstring(NSString *s, uint8_t *buf, size_t cap) {
    if (!buf || cap == 0 || !s) return 0;
    NSData *data = [s dataUsingEncoding:NSUTF8StringEncoding];
    if (!data || data.length == 0) return 0;
    size_t n = data.length < cap ? data.length : cap;
    memcpy(buf, data.bytes, n);
    return (int32_t)n;
}

static size_t quip_json_escape_utf8(const char *src, size_t len, char *dst, size_t cap) {
    if (!src || !dst || cap == 0) return 0;
    static const char hex[] = "0123456789abcdef";
    size_t w = 0;
    for (size_t i = 0; i < len; i++) {
        unsigned char c = (unsigned char)src[i];
        size_t need = (c == '"' || c == '\\' || c == '\n' || c == '\r' || c == '\t') ? 2 : (c < 0x20 ? 6 : 1);
        if (w + need > cap) break;
        switch (c) {
            case '"':  dst[w++] = '\\'; dst[w++] = '"'; break;
            case '\\': dst[w++] = '\\'; dst[w++] = '\\'; break;
            case '\n': dst[w++] = '\\'; dst[w++] = 'n'; break;
            case '\r': dst[w++] = '\\'; dst[w++] = 'r'; break;
            case '\t': dst[w++] = '\\'; dst[w++] = 't'; break;
            default:
                if (c < 0x20) {
                    dst[w++] = '\\'; dst[w++] = 'u'; dst[w++] = '0'; dst[w++] = '0';
                    dst[w++] = hex[(c >> 4) & 0xF];
                    dst[w++] = hex[c & 0xF];
                } else {
                    dst[w++] = (char)c;
                }
                break;
        }
    }
    return w;
}

static NSString *quip_json_escape(NSString *s) {
    if (!s || s.length == 0) return @"";
    const char *utf8 = s.UTF8String;
    if (!utf8) return @"";
    size_t len = strlen(utf8);
    if (len <= 1024) {
        char stackBuf[6144];
        size_t n = quip_json_escape_utf8(utf8, len, stackBuf, sizeof(stackBuf));
        return [[NSString alloc] initWithBytes:stackBuf length:n encoding:NSUTF8StringEncoding] ?: @"";
    }
    size_t cap = len * 6 + 1;
    char *heapBuf = (char *)malloc(cap);
    if (!heapBuf) return @"";
    size_t n = quip_json_escape_utf8(utf8, len, heapBuf, cap);
    NSString *res = [[NSString alloc] initWithBytes:heapBuf length:n encoding:NSUTF8StringEncoding] ?: @"";
    free(heapBuf);
    return res;
}

static BOOL quip_buf_append(char *dst, size_t cap, size_t *pos, const char *src, size_t len) {
    if (*pos + len > cap) return NO;
    if (len > 0) memcpy(dst + *pos, src, len);
    *pos += len;
    return YES;
}

static BOOL quip_buf_append_cstr(char *dst, size_t cap, size_t *pos, const char *s) {
    return s ? quip_buf_append(dst, cap, pos, s, strlen(s)) : YES;
}

static BOOL quip_buf_append_json_str(char *dst, size_t cap, size_t *pos, const char *s) {
    if (!s) return YES;
    size_t avail = cap > *pos ? (cap - *pos) : 0;
    size_t n = quip_json_escape_utf8(s, strlen(s), dst + *pos, avail);
    *pos += n;
    return YES;
}

static uint32_t quip_asr_threads(void) {
    static uint32_t cached = 0;
    if (cached > 0) return cached;
    int32_t p = 0;
    size_t sz = sizeof(p);
    if (sysctlbyname("hw.perflevel0.physicalcpu", &p, &sz, NULL, 0) == 0 && p > 0) {
        // 4 P-core threads minimizes barrier overhead & prevents E-core spillover during streaming.
        cached = (uint32_t)(p > 4 ? 4 : p);
    } else {
        cached = 4;
    }
    return cached;
}

static double quip_process_rss_mb(void) {
    struct task_vm_info vm;
    mach_msg_type_number_t vm_count = TASK_VM_INFO_COUNT;
    if (task_info(mach_task_self(), TASK_VM_INFO, (task_info_t)&vm, &vm_count) == KERN_SUCCESS && vm.phys_footprint > 0) {
        return (double)vm.phys_footprint / (1024.0 * 1024.0);
    }
    struct mach_task_basic_info info;
    mach_msg_type_number_t count = MACH_TASK_BASIC_INFO_COUNT;
    if (task_info(mach_task_self(), MACH_TASK_BASIC_INFO, (task_info_t)&info, &count) == KERN_SUCCESS) {
        return (double)info.resident_size / (1024.0 * 1024.0);
    }
    return 0.0;
}

static void quip_trim_malloc_zones(void) {
    malloc_zone_pressure_relief(NULL, 0);
}

static uint8_t *quip_read_file_bytes(const char *path, size_t *out_len) {
    *out_len = 0;
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    if (fseek(f, 0, SEEK_END) != 0) { fclose(f); return NULL; }
    long sz = ftell(f);
    if (sz <= 0) { fclose(f); return NULL; }
    rewind(f);
    uint8_t *buf = (uint8_t *)malloc((size_t)sz);
    if (!buf) { fclose(f); return NULL; }
    size_t rd = fread(buf, 1, (size_t)sz, f);
    fclose(f);
    if (rd != (size_t)sz) { free(buf); return NULL; }
    *out_len = rd;
    return buf;
}

static BOOL quip_gunzip_file(NSString *srcPath, NSString *dstPath) {
    NSFileManager *fm = [NSFileManager defaultManager];
    FILE *src = fopen(srcPath.fileSystemRepresentation, "rb");
    if (!src) return NO;
    NSString *tmpPath = [dstPath stringByAppendingString:@".tmp"];
    [fm removeItemAtPath:tmpPath error:nil];

    FILE *out = fopen(tmpPath.fileSystemRepresentation, "wb");
    if (!out) { fclose(src); return NO; }

    z_stream zs;
    memset(&zs, 0, sizeof(zs));
    if (inflateInit2(&zs, 16 + MAX_WBITS) != Z_OK) {
        fclose(out);
        fclose(src);
        [fm removeItemAtPath:tmpPath error:nil];
        return NO;
    }

    uint8_t inBuf[65536];
    uint8_t outBuf[65536];
    BOOL ok = YES;
    BOOL sawMemberEnd = NO;

    for (;;) {
        size_t rd = fread(inBuf, 1, sizeof(inBuf), src);
        if (rd == 0) {
            if (ferror(src) || !sawMemberEnd) ok = NO;
            break;
        }
        zs.next_in = inBuf;
        zs.avail_in = (uInt)rd;
        while (zs.avail_in > 0) {
            if (sawMemberEnd) {
                if (inflateReset(&zs) != Z_OK) { ok = NO; break; }
                sawMemberEnd = NO;
            }
            zs.next_out = outBuf;
            zs.avail_out = sizeof(outBuf);
            int rc = inflate(&zs, Z_NO_FLUSH);
            size_t produced = sizeof(outBuf) - zs.avail_out;
            if (produced > 0 && fwrite(outBuf, 1, produced, out) != produced) {
                ok = NO;
                break;
            }
            if (rc == Z_STREAM_END) {
                sawMemberEnd = YES;
                continue;
            }
            if (rc != Z_OK && rc != Z_BUF_ERROR) {
                ok = NO;
                break;
            }
        }
        if (!ok) break;
    }

    inflateEnd(&zs);
    if (fclose(out) != 0) ok = NO;
    fclose(src);

    if (!ok) {
        [fm removeItemAtPath:tmpPath error:nil];
        return NO;
    }
    [fm removeItemAtPath:dstPath error:nil];
    return [fm moveItemAtPath:tmpPath toPath:dstPath error:nil];
}

// ---------------------------------------------------------------------------
// Thread-safe event ring + pipe wakeup
// ---------------------------------------------------------------------------

typedef struct {
    uint32_t kind;
    NSData  *payload;
} QuipEvent;

#define QUIP_EVENT_RING_CAP 128

static int g_wake_pipe[2] = {-1, -1};
static os_unfair_lock g_event_lock = OS_UNFAIR_LOCK_INIT;
static QuipEvent g_event_ring[QUIP_EVENT_RING_CAP];
static uint32_t g_event_head = 0;
static uint32_t g_event_tail = 0;

static void quip_signal_wake(void) {
    if (g_wake_pipe[1] >= 0) {
        uint8_t b = 1;
        ssize_t unused = write(g_wake_pipe[1], &b, 1);
        (void)unused;
    }
}

static void quip_push_event_data(uint32_t kind, NSData *data) {
    os_unfair_lock_lock(&g_event_lock);
    BOOL wasEmpty = (g_event_head == g_event_tail);
    uint32_t next_tail = (g_event_tail + 1u) % QUIP_EVENT_RING_CAP;
    if (next_tail == g_event_head) {
        // Drop oldest event if full so final/control events never drop.
        g_event_ring[g_event_head].payload = nil;
        g_event_head = (g_event_head + 1u) % QUIP_EVENT_RING_CAP;
    }
    g_event_ring[g_event_tail].kind = kind;
    g_event_ring[g_event_tail].payload = data;
    g_event_tail = next_tail;
    os_unfair_lock_unlock(&g_event_lock);
    // Coalesce burst wakeups without losing any signal: write only on empty -> non-empty;
    // quip_bridge_poll_event re-signals whenever items remain after popping one.
    if (wasEmpty) quip_signal_wake();
}

static void quip_push_event_bytes(uint32_t kind, const char *bytes, size_t len) {
    NSData *data = (bytes && len > 0) ? [NSData dataWithBytes:bytes length:len] : nil;
    quip_push_event_data(kind, data);
}

static void quip_push_event(uint32_t kind, NSString *payload) {
    NSData *data = payload.length > 0 ? [payload dataUsingEncoding:NSUTF8StringEncoding] : nil;
    quip_push_event_data(kind, data);
}

// ---------------------------------------------------------------------------
// Bridge global state
// ---------------------------------------------------------------------------

static BOOL g_initialized = NO;
static NSString *g_models_dir = nil;
static NSString *g_assets_dir = nil;

// Config (guarded by g_cfg_lock)
static os_unfair_lock g_cfg_lock = OS_UNFAIR_LOCK_INIT;
static NSString *g_pack_id = @"en-es-it-pt";
static NSString *g_lang_mode = @"AUTO";
static NSString *g_selected_mic_uid = @"";
static int32_t   g_standby_idle_sec = 45;
static int32_t   g_sound_cues = 1;
static NSString *g_bias_title = @"";
static NSString *g_bias_caption = @"";
static NSString *g_bias_desc = @"";

// Wave bars (11 bars with 120Hz dt-based spring/harmonic physics, guarded by g_wave_lock)
#define QUIP_WAVE_BARS 11
static os_unfair_lock g_wave_lock = OS_UNFAIR_LOCK_INIT;
static float  g_wave_bars[QUIP_WAVE_BARS] = {0};
static float  g_voice_target = 0.0f;
static float  g_voice_flux = 0.0f;
static float  g_voice_env = 0.0f;
static float  g_wave_phase = 0.0f;
static double g_wave_last_tick_sec = 0.0;
static double g_voice_last_pcm_sec = 0.0;
static NSString *g_live_preview = @"";

// App Nap & latency-critical activity assertions (allows Mac idle sleep; prevents background timer/IPC throttling)
static os_unfair_lock g_act_lock = OS_UNFAIR_LOCK_INIT;
static id<NSObject>   g_standby_activity = nil;
static id<NSObject>   g_capture_activity = nil;

// Zero-alloc SPSC PCM ring buffer (CoreAudio HAL IOProc -> g_asr_queue at native device rate; freed in standby!)
#define QUIP_PCM_RING_CAP 131072u
static os_unfair_lock g_pcm_lock = OS_UNFAIR_LOCK_INIT;
static float         *g_pcm_ring = NULL;
static uint32_t       g_pcm_head = 0;
static uint32_t       g_pcm_tail = 0;
static uint64_t       g_pcm_token = 0;
static double         g_pcm_sample_rate = 48000.0;
static BOOL           g_pcm_drain_scheduled = NO;

// Dedicated high-QoS queue for CoreAudio HAL control so mic startup never stalls UI or hotkey events.
static dispatch_queue_t g_audio_queue = NULL;
// Dedicated background queue for Accessibility AXUIElement IPC snapshots (keeps main thread at 0ms stall).
static dispatch_queue_t g_aux_queue = NULL;

// TinyASR worker queue + state (status snapshots guarded by g_status_lock)
static os_unfair_lock g_status_lock = OS_UNFAIR_LOCK_INIT;
static dispatch_queue_t g_asr_queue = NULL;
static dispatch_source_t g_hibernate_timer = NULL;
static tinyasr_models *g_asr_models = NULL;
static TinylidModel   *g_lid_model = NULL;
static NSString       *g_loaded_pack_id = nil;
static NSString       *g_engine_state_name = @"standby";
static NSString       *g_engine_error = @"";
static BOOL            g_has_vad = NO;
static BOOL            g_has_lid = NO;
static BOOL            g_has_para = NO;
static NSString       *g_supported_langs = @"pt,en,es,it";
static BOOL            g_bundled_models_unpacked = NO;
static NSString       *g_cached_ready_pack = nil;
static BOOL            g_cached_pack_ready = NO;
static BOOL            g_models_frozen = NO;
static BOOL            g_models_hibernated = NO;
static BOOL            g_mic_authorized_cached = NO;

static tinyasr_session *g_session = NULL;
static BOOL             g_session_active = NO;
static BOOL             g_awaiting_lid = NO;
static NSString        *g_session_lang = @"pt";
static float           *g_lid_buf = NULL;
static size_t           g_lid_buf_len = 0;
static size_t           g_lid_buf_cap = 0;
static size_t           g_lid_speech_samples = 0;
static uint64_t         g_total_samples = 0;
static double           g_inference_sec = 0.0;
static uint64_t         g_capture_token = 0;
static NSMutableString *g_committed_text = nil;
static NSMutableString *g_partial_text = nil;
static NSString        *g_last_partial_json = nil;
static NSString        *g_session_ctx_title = nil;
static NSString        *g_session_ctx_caption = nil;
static NSString        *g_session_ctx_desc = nil;

// Direct CoreAudio HAL IOProc capture (~1.5 ms start / ~2.5 ms first PCM vs ~110 ms AudioQueue!).
#define QUIP_ASR_BATCH_FRAMES 1024u
#define QUIP_FIR_TAPS         25
static os_unfair_lock          g_audio_lock = OS_UNFAIR_LOCK_INIT;
static AudioDeviceID           g_hal_dev = kAudioObjectUnknown;
static AudioDeviceIOProcID     g_hal_proc_id = NULL;
static NSString               *g_hal_device_uid = nil;
static _Atomic double          g_hal_sample_rate = 48000.0;
static UInt32                  g_hal_channels = 1;
static UInt32                  g_hal_format_flags = kAudioFormatFlagIsFloat;
static UInt32                  g_hal_bytes_per_frame = sizeof(float);
static UInt32                  g_hal_bits_per_channel = 32;
static BOOL                    g_hal_is_non_interleaved = NO;
static BOOL                    g_hal_default_listener_installed = NO;
static BOOL                    g_mic_prepared_once = NO;
static _Atomic BOOL            g_capturing = false;
static _Atomic uint64_t        g_hal_active_token = 0;
static _Atomic BOOL            g_hal_first_pcm_seen = false;
static _Atomic double          g_hal_first_pcm_sec = 0.0;
static _Atomic uint32_t        g_hal_first_pcm_frames = 0;
static _Atomic BOOL            g_hal_first_pcm_logged = false;
static double                  g_ptt_down_sec = 0.0;

// Streaming resampler state (owned exclusively by g_asr_queue).
static float                   g_fir_hist[QUIP_FIR_TAPS - 1] = {0};
static uint32_t                g_fir_hist_len = 0;
static uint32_t                g_fir_phase = 0;
static AudioConverterRef       g_audio_conv = NULL;
static double                  g_audio_conv_in_sr = 0.0;
static double                  g_lin_pos = 0.0;
static float                   g_lin_prev = 0.0f;
static BOOL                    g_lin_has_prev = NO;

// Focused field snapshot taken at PTT_DOWN / before delivery
static os_unfair_lock       g_focus_lock = OS_UNFAIR_LOCK_INIT;
static AXUIElementRef       g_focus_elem = NULL;
static NSString            *g_focus_app_name = @"";
static NSString            *g_focus_bundle_id = @"";
static NSString            *g_focus_prefix = @"";
static NSString            *g_focus_suffix = @"";
static BOOL                 g_focus_editable = NO;
static BOOL                 g_focus_is_secure = NO;
static _Atomic uint64_t     g_focus_req_seq = 0;
static _Atomic uint64_t     g_focus_done_seq = 0;
static dispatch_semaphore_t g_focus_sem = NULL;
static CGEventSourceRef     g_paste_ev_src = NULL;

// Post-dictation correction watcher (active max 20s after paste)
static dispatch_source_t g_watch_timer = NULL;
static AXUIElementRef    g_watch_elem = NULL;
static NSString         *g_watch_bundle_id = nil;
static NSString         *g_watch_prefix = nil;
static NSString         *g_watch_suffix = nil;
static NSString         *g_watch_injected = nil;
static NSString         *g_watch_full_after_paste = nil;
static NSString         *g_watch_latest_text = nil;
static NSUInteger        g_watch_dict_start = 0;
static NSUInteger        g_watch_dict_end = 0;
static double            g_watch_last_change_sec = 0.0;
static double            g_watch_start_sec = 0.0;
static BOOL              g_watch_captured_paste_baseline = NO;
static BOOL              g_watch_had_relevant_edit = NO;

// Hotkey & menu bar state
static CFMachPortRef      g_event_tap = NULL;
static CFRunLoopSourceRef g_event_tap_src = NULL;
static CFMachPortRef      g_key_event_tap = NULL;
static CFRunLoopSourceRef g_key_event_tap_src = NULL;
static id                 g_global_flags_monitor = nil;
static id                 g_local_flags_monitor = nil;
static BOOL               g_left_opt_down = NO;
static BOOL               g_opt_combo_aborted = NO;

@interface QuipTrayTarget : NSObject
- (void)openMainWindow:(id)sender;
- (void)quitApp:(id)sender;
- (void)onAppDidBecomeActive:(NSNotification *)note;
@end

static NSStatusItem   *g_status_item = nil;
static QuipTrayTarget *g_tray_target = nil;
static NSImage        *g_dock_icon_img = nil;
static NSImage        *g_tray_img_idle = nil;
static NSImage        *g_tray_img_rec = nil;
static NSImage        *g_tray_img_busy = nil;
static NSSound        *g_snd_start = nil;
static NSSound        *g_snd_done = nil;
static NSSound        *g_snd_cancel = nil;
static BOOL            g_want_dock_visible = YES;
static double          g_dock_hidden_since_sec = 0.0;

static void quip_apply_dock_visibility_on_main(BOOL visible) {
    BOOL wasHidden = !g_want_dock_visible;
    g_want_dock_visible = visible;
    if (visible) {
        if (wasHidden || [NSApp activationPolicy] != NSApplicationActivationPolicyRegular) {
            [NSApp setActivationPolicy:NSApplicationActivationPolicyRegular];
            if (g_dock_icon_img) {
                [NSApp setApplicationIconImage:g_dock_icon_img];
            }
            quip_log("dock_policy -> Regular (active in Dock)");
        }
    } else {
        g_dock_hidden_since_sec = quip_monotonic_sec();
        // Wait 25ms so Runner closes Main NSWindow first, then switch to Accessory (removes Dock active dot & Cmd+Tab).
        dispatch_after(dispatch_time(DISPATCH_TIME_NOW, 25 * NSEC_PER_MSEC), dispatch_get_main_queue(), ^{
            if (!g_want_dock_visible && [NSApp activationPolicy] != NSApplicationActivationPolicyAccessory) {
                g_dock_hidden_since_sec = quip_monotonic_sec();
                [NSApp setActivationPolicy:NSApplicationActivationPolicyAccessory];
                quip_log("dock_policy -> Accessory (closed in Dock, active in menu bar)");
            }
        });
    }
}

static void quip_restore_dock_and_show_main_on_main(const char *source) {
    quip_log("reopen_main (%s)", source);
    quip_apply_dock_visibility_on_main(YES);
    quip_push_event(QUIP_EV_TRAY_SHOW, @"");
    [NSApp activateIgnoringOtherApps:YES];
}

@implementation QuipTrayTarget
- (void)openMainWindow:(id)sender {
    (void)sender;
    quip_restore_dock_and_show_main_on_main("tray_menu");
}
- (void)quitApp:(id)sender {
    (void)sender;
    quip_log("trayQuit -> terminating app");
    [NSApp terminate:nil];
}
- (void)onAppDidBecomeActive:(NSNotification *)note {
    (void)note;
    // Clicking the pinned Dock icon or Spotlight/Finder while closed in Accessory mode activates NSApp.
    if (!g_want_dock_visible && (quip_monotonic_sec() - g_dock_hidden_since_sec) > 0.35) {
        quip_restore_dock_and_show_main_on_main("dock_activate");
    }
}
@end

// Forward declarations
static void quip_start_audio_capture_internal(void);
static void quip_stop_audio_capture_internal(void);
static void quip_stop_correction_watch_internal(BOOL commit_pending);
static void quip_update_wave_bars_from_pcm(const float *pcm, size_t n, double sample_rate);
static void quip_reset_resampler_on_asr_queue(void);
static void quip_dispose_audio_conv_on_asr_queue(void);

// ---------------------------------------------------------------------------
// Focused AXUIElement inspection & correction watcher
// ---------------------------------------------------------------------------

static BOOL quip_is_terminal_or_editor_bundle(NSString *bundleId) {
    if (!bundleId || bundleId.length == 0) return NO;
    static NSSet *bundles = nil;
    static dispatch_once_t onceToken;
    dispatch_once(&onceToken, ^{
        bundles = [NSSet setWithArray:@[
            @"com.apple.Terminal",
            @"com.googlecode.iterm2",
            @"com.mitchellh.ghostty",
            @"dev.warp.Warp-Stable",
            @"net.kovidgoyal.kitty",
            @"org.alacritty",
            @"com.microsoft.VSCode",
            @"com.todesktop.230313mzl4w4u92", // Cursor
            @"dev.zed.Zed",
            @"com.tinyspeck.slackmacgap",
            @"com.hnc.Discord",
            @"md.obsidian",
            @"notion.id"
        ]];
    });
    return [bundles containsObject:bundleId];
}

static BOOL quip_ax_read_string_attr(AXUIElementRef elem, CFStringRef attr, NSString **outStr) {
    if (!elem) return NO;
    CFTypeRef val = NULL;
    if (AXUIElementCopyAttributeValue(elem, attr, &val) != kAXErrorSuccess || !val) {
        return NO;
    }
    BOOL ok = NO;
    if (CFGetTypeID(val) == CFStringGetTypeID()) {
        *outStr = [(__bridge NSString *)val copy];
        ok = YES;
    }
    CFRelease(val);
    return ok;
}

static BOOL quip_ax_is_editable(AXUIElementRef elem, NSString *bundleId, BOOL *outSecure) {
    if (outSecure) *outSecure = NO;
    if (!elem) return NO;
    NSString *role = nil;
    NSString *subrole = nil;
    quip_ax_read_string_attr(elem, kAXRoleAttribute, &role);
    quip_ax_read_string_attr(elem, kAXSubroleAttribute, &subrole);

    // Never inspect or paste into password fields.
    if ([subrole isEqualToString:@"AXSecureTextField"] || [role isEqualToString:@"AXSecureTextField"]) {
        if (outSecure) *outSecure = YES;
        return NO;
    }
    if ([role isEqualToString:(NSString *)kAXTextFieldRole] ||
        [role isEqualToString:(NSString *)kAXTextAreaRole] ||
        [role isEqualToString:(NSString *)kAXComboBoxRole] ||
        [subrole isEqualToString:@"AXSearchField"]) {
        return YES;
    }
    Boolean settable = false;
    if (AXUIElementIsAttributeSettable(elem, kAXValueAttribute, &settable) == kAXErrorSuccess && settable) {
        return YES;
    }
    CFTypeRef selRange = NULL;
    if (AXUIElementCopyAttributeValue(elem, kAXSelectedTextRangeAttribute, &selRange) == kAXErrorSuccess && selRange) {
        CFRelease(selRange);
        // WebAreas/Electron editors expose selected text range when caret is active.
        if ([role isEqualToString:@"AXWebArea"] || [role isEqualToString:@"AXGroup"] || quip_is_terminal_or_editor_bundle(bundleId)) {
            return YES;
        }
    }
    if (quip_is_terminal_or_editor_bundle(bundleId) &&
        ![role isEqualToString:(NSString *)kAXMenuItemRole] &&
        ![role isEqualToString:(NSString *)kAXMenuRole]) {
        return YES;
    }
    return NO;
}

static BOOL quip_ax_read_text_with_fallback(AXUIElementRef elem, NSString **outStr, CFRange *outWindowRange) {
    if (!elem) return NO;
    if (outWindowRange) *outWindowRange = CFRangeMake(0, 0);
    // Fast path: direct kAXValueAttribute (native NSTextField/NSTextView/Notes/Messages/Safari fields)
    NSString *val = nil;
    if (quip_ax_read_string_attr(elem, kAXValueAttribute, &val) && val != nil) {
        *outStr = val;
        if (outWindowRange) *outWindowRange = CFRangeMake(0, (CFIndex)val.length);
        return YES;
    }
    // Fallback for Chromium/Electron/WebKit editors (Cursor, VS Code, Chrome, Slack, Notion):
    // query kAXNumberOfCharactersAttribute + kAXStringForRangeParameterizedAttribute around the caret.
    CFTypeRef lenRef = NULL;
    if (AXUIElementCopyAttributeValue(elem, kAXNumberOfCharactersAttribute, &lenRef) != kAXErrorSuccess || !lenRef) {
        return NO;
    }
    NSInteger totalChars = 0;
    if (CFGetTypeID(lenRef) == CFNumberGetTypeID()) {
        CFNumberGetValue((CFNumberRef)lenRef, kCFNumberNSIntegerType, &totalChars);
    }
    CFRelease(lenRef);
    if (totalChars <= 0) {
        *outStr = @"";
        return YES;
    }
    NSInteger start = 0;
    NSInteger take = totalChars;
    if (totalChars > 2400) {
        // Center a 2400-char window around the caret (or tail if caret range unavailable).
        NSInteger caret = totalChars;
        CFTypeRef rangeRef = NULL;
        if (AXUIElementCopyAttributeValue(elem, kAXSelectedTextRangeAttribute, &rangeRef) == kAXErrorSuccess && rangeRef) {
            CFRange sel = CFRangeMake(totalChars, 0);
            if (AXValueGetValue((AXValueRef)rangeRef, kAXValueTypeCFRange, &sel) && sel.location >= 0) {
                caret = (NSInteger)sel.location;
            }
            CFRelease(rangeRef);
        }
        start = caret > 1600 ? (caret - 1600) : 0;
        take = (start + 2400 <= totalChars) ? 2400 : (totalChars - start);
    }
    CFRange reqRange = CFRangeMake((CFIndex)start, (CFIndex)take);
    AXValueRef axRange = AXValueCreate(kAXValueTypeCFRange, &reqRange);
    if (!axRange) return NO;
    CFTypeRef strRef = NULL;
    AXError err = AXUIElementCopyParameterizedAttributeValue(elem, kAXStringForRangeParameterizedAttribute, axRange, &strRef);
    CFRelease(axRange);
    if (err != kAXErrorSuccess || !strRef) return NO;
    BOOL ok = NO;
    if (CFGetTypeID(strRef) == CFStringGetTypeID()) {
        *outStr = [(__bridge NSString *)strRef copy];
        if (outWindowRange) *outWindowRange = reqRange;
        ok = YES;
    }
    CFRelease(strRef);
    return ok;
}

static void quip_snapshot_focused_field_bg(NSString *appName, NSString *bundleId, uint64_t reqSeq) {
    AXUIElementRef focused = NULL;
    BOOL editable = NO;
    BOOL isSecure = NO;
    NSString *prefix = @"";
    NSString *suffix = @"";

    if (AXIsProcessTrusted()) {
        AXUIElementRef sysWide = AXUIElementCreateSystemWide();
        AXUIElementSetMessagingTimeout(sysWide, 0.12f);
        CFTypeRef focusedRef = NULL;
        if (AXUIElementCopyAttributeValue(sysWide, kAXFocusedUIElementAttribute, &focusedRef) == kAXErrorSuccess && focusedRef) {
            focused = (AXUIElementRef)focusedRef; // retained
            AXUIElementSetMessagingTimeout(focused, 0.12f);
            editable = quip_ax_is_editable(focused, bundleId, &isSecure);
            if (editable) {
                NSString *fullText = nil;
                CFRange winRange = CFRangeMake(0, 0);
                if (quip_ax_read_text_with_fallback(focused, &fullText, &winRange) && fullText.length > 0) {
                    CFTypeRef rangeRef = NULL;
                    CFRange sel = CFRangeMake(winRange.location + (CFIndex)fullText.length, 0);
                    if (AXUIElementCopyAttributeValue(focused, kAXSelectedTextRangeAttribute, &rangeRef) == kAXErrorSuccess && rangeRef) {
                        AXValueGetValue((AXValueRef)rangeRef, kAXValueTypeCFRange, &sel);
                        CFRelease(rangeRef);
                    }
                    NSInteger relLoc = (NSInteger)sel.location - (NSInteger)winRange.location;
                    if (relLoc < 0) relLoc = 0;
                    if ((NSUInteger)relLoc > fullText.length) relLoc = (NSInteger)fullText.length;
                    NSUInteger loc = (NSUInteger)relLoc;
                    NSUInteger len = sel.length >= 0 ? (NSUInteger)sel.length : 0;
                    NSUInteger end = (loc + len <= fullText.length) ? (loc + len) : fullText.length;
                    prefix = [fullText substringToIndex:loc];
                    suffix = [fullText substringFromIndex:end];
                }
            }
        }
        CFRelease(sysWide);
    }

    os_unfair_lock_lock(&g_focus_lock);
    if (g_focus_elem) CFRelease(g_focus_elem);
    g_focus_elem = focused; // takes ownership
    g_focus_app_name = appName ?: @"";
    g_focus_bundle_id = bundleId ?: @"";
    g_focus_prefix = prefix;
    g_focus_suffix = suffix;
    g_focus_editable = editable;
    g_focus_is_secure = isSecure;
    os_unfair_lock_unlock(&g_focus_lock);

    if (reqSeq > 0) {
        atomic_store_explicit(&g_focus_done_seq, reqSeq, memory_order_release);
        if (g_focus_sem) dispatch_semaphore_signal(g_focus_sem);
    }
}

static void quip_snapshot_focused_field_async(void) {
    NSRunningApplication *front = [NSWorkspace sharedWorkspace].frontmostApplication;
    NSString *appName = [front.localizedName copy] ?: @"";
    NSString *bundleId = [front.bundleIdentifier copy] ?: @"";
    uint64_t seq = atomic_fetch_add_explicit(&g_focus_req_seq, 1, memory_order_acq_rel) + 1;
    if (g_aux_queue) {
        dispatch_async(g_aux_queue, ^{
            quip_snapshot_focused_field_bg(appName, bundleId, seq);
        });
    } else {
        quip_snapshot_focused_field_bg(appName, bundleId, seq);
    }
}

static NSString *quip_extract_edited_segment(NSString *fullText, NSString *prefix, NSString *suffix) {
    if (!fullText) return @"";
    NSString *seg = fullText;
    if (prefix.length > 0 && [seg hasPrefix:prefix]) {
        seg = [seg substringFromIndex:prefix.length];
    }
    if (suffix.length > 0 && [seg hasSuffix:suffix]) {
        seg = [seg substringToIndex:seg.length - suffix.length];
    }
    return [seg stringByTrimmingCharactersInSet:[NSCharacterSet whitespaceAndNewlineCharacterSet]];
}

static void quip_diff_bounds(NSString *beforeText, NSString *afterText,
                             NSUInteger *outPrefix, NSUInteger *outSuffix) {
    NSUInteger lb = beforeText.length;
    NSUInteger la = afterText.length;
    NSUInteger minLen = lb < la ? lb : la;
    NSUInteger p = 0;
    while (p < minLen && [beforeText characterAtIndex:p] == [afterText characterAtIndex:p]) {
        p++;
    }
    NSUInteger s = 0;
    while (s < (minLen - p) &&
           [beforeText characterAtIndex:(lb - 1 - s)] == [afterText characterAtIndex:(la - 1 - s)]) {
        s++;
    }
    *outPrefix = p;
    *outSuffix = s;
}

// Extract a compact local window (±3 words) around the actual change between baseline and edited full text,
// so edits inside long documents never overflow the 28-token LCS cap even if prefix/suffix shifted!
static void quip_extract_local_diff_window(NSString *beforeText, NSString *afterText,
                                           NSString **outOrigWin, NSString **outEditWin) {
    NSUInteger lb = beforeText.length;
    NSUInteger la = afterText.length;
    NSUInteger p = 0, s = 0;
    quip_diff_bounds(beforeText, afterText, &p, &s);
    // Expand left by up to 3 whitespace boundaries
    NSCharacterSet *ws = [NSCharacterSet whitespaceAndNewlineCharacterSet];
    NSUInteger start = p;
    int spaces = 0;
    while (start > 0) {
        unichar c = [beforeText characterAtIndex:(start - 1)];
        if ([ws characterIsMember:c]) {
            spaces++;
            if (spaces > 3) break;
        }
        start--;
    }
    // Expand right in beforeText and afterText by up to 3 whitespace boundaries
    NSUInteger endB = lb - s;
    spaces = 0;
    while (endB < lb) {
        unichar c = [beforeText characterAtIndex:endB];
        if ([ws characterIsMember:c]) {
            spaces++;
            if (spaces > 3) break;
        }
        endB++;
    }
    NSUInteger endA = la - s;
    spaces = 0;
    while (endA < la) {
        unichar c = [afterText characterAtIndex:endA];
        if ([ws characterIsMember:c]) {
            spaces++;
            if (spaces > 3) break;
        }
        endA++;
    }
    *outOrigWin = [[beforeText substringWithRange:NSMakeRange(start, endB - start)]
        stringByTrimmingCharactersInSet:ws];
    *outEditWin = [[afterText substringWithRange:NSMakeRange(start, endA - start)]
        stringByTrimmingCharactersInSet:ws];
}

static void quip_commit_watch_if_edited(void) {
    if (!g_watch_injected || !g_watch_latest_text) return;
    if (g_watch_full_after_paste && [g_watch_latest_text isEqualToString:g_watch_full_after_paste]) {
        return;
    }
    NSString *origWin = nil;
    NSString *editWin = nil;
    if (g_watch_full_after_paste && g_watch_full_after_paste.length > 0) {
        NSUInteger lb = g_watch_full_after_paste.length;
        NSUInteger la = g_watch_latest_text.length;
        NSUInteger p = 0, s = 0;
        quip_diff_bounds(g_watch_full_after_paste, g_watch_latest_text, &p, &s);
        NSUInteger editEndB = lb - s;
        // Ignore edits completely outside the dictated span (e.g. user moved on and typed a new sentence).
        if (p >= g_watch_dict_end) {
            g_watch_full_after_paste = [g_watch_latest_text copy];
            return;
        }
        if (editEndB <= g_watch_dict_start) {
            NSInteger delta = (NSInteger)la - (NSInteger)lb;
            g_watch_dict_start = (NSInteger)g_watch_dict_start + delta > 0 ? (NSUInteger)((NSInteger)g_watch_dict_start + delta) : 0;
            g_watch_dict_end = (NSInteger)g_watch_dict_end + delta > (NSInteger)g_watch_dict_start
                ? (NSUInteger)((NSInteger)g_watch_dict_end + delta)
                : g_watch_dict_start;
            g_watch_full_after_paste = [g_watch_latest_text copy];
            return;
        }
        quip_extract_local_diff_window(g_watch_full_after_paste, g_watch_latest_text, &origWin, &editWin);
        NSInteger delta = (NSInteger)la - (NSInteger)lb;
        g_watch_dict_end = (NSInteger)g_watch_dict_end + delta > (NSInteger)g_watch_dict_start
            ? (NSUInteger)((NSInteger)g_watch_dict_end + delta)
            : g_watch_dict_start;
    } else {
        origWin = [g_watch_injected stringByTrimmingCharactersInSet:[NSCharacterSet whitespaceAndNewlineCharacterSet]];
        editWin = quip_extract_edited_segment(g_watch_latest_text, g_watch_prefix, g_watch_suffix);
    }
    if (origWin.length > 0 && editWin.length > 0 && ![editWin isEqualToString:origWin]) {
        NSString *prefixTail = g_watch_prefix.length > 160
            ? [g_watch_prefix substringFromIndex:g_watch_prefix.length - 160]
            : (g_watch_prefix ?: @"");
        char jsonBuf[4096];
        size_t jn = 0;
        quip_buf_append_cstr(jsonBuf, sizeof(jsonBuf), &jn, "{\"dictated\":\"");
        quip_buf_append_json_str(jsonBuf, sizeof(jsonBuf), &jn, origWin.UTF8String);
        quip_buf_append_cstr(jsonBuf, sizeof(jsonBuf), &jn, "\",\"edited\":\"");
        quip_buf_append_json_str(jsonBuf, sizeof(jsonBuf), &jn, editWin.UTF8String);
        quip_buf_append_cstr(jsonBuf, sizeof(jsonBuf), &jn, "\",\"prefix\":\"");
        quip_buf_append_json_str(jsonBuf, sizeof(jsonBuf), &jn, prefixTail.UTF8String);
        quip_buf_append_cstr(jsonBuf, sizeof(jsonBuf), &jn, "\"}");
        quip_log("watch: observed post-paste edit (orig_len=%lu edit_len=%lu)",
                 (unsigned long)origWin.length, (unsigned long)editWin.length);
        quip_push_event_bytes(QUIP_EV_CORRECTION_OBSERVED, jsonBuf, jn);
        g_watch_full_after_paste = [g_watch_latest_text copy];
    }
}

static void quip_stop_correction_watch_internal(BOOL commit_pending) {
    if (g_watch_timer) {
        dispatch_source_cancel(g_watch_timer);
        g_watch_timer = NULL;
    }
    if (commit_pending) {
        quip_commit_watch_if_edited();
    }
    if (g_watch_elem) {
        CFRelease(g_watch_elem);
        g_watch_elem = NULL;
    }
    g_watch_bundle_id = nil;
    g_watch_prefix = nil;
    g_watch_suffix = nil;
    g_watch_injected = nil;
    g_watch_full_after_paste = nil;
    g_watch_latest_text = nil;
    g_watch_dict_start = 0;
    g_watch_dict_end = 0;
    g_watch_captured_paste_baseline = NO;
    g_watch_had_relevant_edit = NO;
}

static void quip_begin_correction_watch(AXUIElementRef elem, NSString *bundleId,
                                        NSString *prefix, NSString *suffix, NSString *injectedText) {
    if (!elem || injectedText.length == 0 || !g_aux_queue) return;
    AXUIElementRef retainedElem = (AXUIElementRef)CFRetain(elem);
    AXUIElementSetMessagingTimeout(retainedElem, 0.12f);
    NSString *bCopy = [bundleId copy] ?: @"";
    NSString *pCopy = [prefix copy] ?: @"";
    NSString *sCopy = [suffix copy] ?: @"";
    NSString *injCopy = [injectedText copy];
    NSString *injTrim = [injCopy stringByTrimmingCharactersInSet:[NSCharacterSet whitespaceAndNewlineCharacterSet]];
    NSString *injAnchor = injTrim.length > 18 ? [injTrim substringToIndex:18] : injTrim;
    NSString *prePasteFull = [pCopy stringByAppendingString:sCopy];

    // Run post-paste AX polling off the main thread on g_aux_queue so UI never stutters!
    dispatch_async(g_aux_queue, ^{
        quip_stop_correction_watch_internal(YES);

        g_watch_elem = retainedElem; // takes ownership
        g_watch_bundle_id = bCopy;
        g_watch_prefix = pCopy;
        g_watch_suffix = sCopy;
        g_watch_injected = injCopy;
        g_watch_full_after_paste = nil;
        g_watch_latest_text = nil;
        g_watch_dict_start = 0;
        g_watch_dict_end = 0;
        g_watch_captured_paste_baseline = NO;
        g_watch_had_relevant_edit = NO;
        g_watch_start_sec = quip_monotonic_sec();
        g_watch_last_change_sec = g_watch_start_sec;
        __block int consecutiveReadFails = 0;

        dispatch_source_t timer = dispatch_source_create(DISPATCH_SOURCE_TYPE_TIMER, 0, 0, g_aux_queue);
        dispatch_source_set_timer(timer, dispatch_time(DISPATCH_TIME_NOW, 180 * NSEC_PER_MSEC), 220 * NSEC_PER_MSEC, 60 * NSEC_PER_MSEC);
        dispatch_source_set_event_handler(timer, ^{
            @autoreleasepool {
                double now = quip_monotonic_sec();
                double maxWatchSec = g_watch_had_relevant_edit ? 20.0 : 12.0;
                if (now - g_watch_start_sec >= maxWatchSec) {
                    quip_stop_correction_watch_internal(g_watch_had_relevant_edit);
                    return;
                }
                NSString *curBundle = [NSWorkspace sharedWorkspace].frontmostApplication.bundleIdentifier ?: @"";
                if (g_watch_bundle_id.length > 0 && ![curBundle isEqualToString:g_watch_bundle_id]) {
                    quip_stop_correction_watch_internal(g_watch_had_relevant_edit);
                    return;
                }
                NSString *curVal = nil;
                if (!quip_ax_read_text_with_fallback(g_watch_elem, &curVal, NULL)) {
                    consecutiveReadFails++;
                    if (consecutiveReadFails >= 3) {
                        quip_log("watch: AX text unreadable for %s (stopped)", g_watch_bundle_id.UTF8String);
                        quip_stop_correction_watch_internal(g_watch_had_relevant_edit);
                    }
                    return;
                }
                consecutiveReadFails = 0;
                if (!g_watch_captured_paste_baseline) {
                    // Wait up to 1.5s for Cmd+V to land before locking baseline so we never snapshot pre-paste text!
                    BOOL pasteLanded = (injAnchor.length > 0 && [curVal containsString:injAnchor])
                        || (curVal.length > prePasteFull.length);
                    if (!pasteLanded && (now - g_watch_start_sec) < 1.5) {
                        return;
                    }
                    g_watch_captured_paste_baseline = YES;
                    g_watch_full_after_paste = [curVal copy];
                    g_watch_latest_text = [curVal copy];
                    g_watch_last_change_sec = now;

                    NSUInteger pLen = (g_watch_prefix.length <= curVal.length && [curVal hasPrefix:g_watch_prefix])
                        ? g_watch_prefix.length : 0;
                    NSUInteger sLen = (g_watch_suffix.length <= (curVal.length - pLen) && [curVal hasSuffix:g_watch_suffix])
                        ? g_watch_suffix.length : 0;
                    if (pLen > 0 || sLen > 0) {
                        g_watch_dict_start = pLen;
                        g_watch_dict_end = curVal.length - sLen;
                    } else if (injTrim.length > 0) {
                        NSRange r = [curVal rangeOfString:injTrim];
                        if (r.location != NSNotFound) {
                            g_watch_dict_start = r.location;
                            g_watch_dict_end = r.location + r.length;
                        } else {
                            g_watch_dict_start = 0;
                            g_watch_dict_end = curVal.length;
                        }
                    } else {
                        g_watch_dict_start = 0;
                        g_watch_dict_end = curVal.length;
                    }
                    // Slow down steady-state AX polling with generous leeway once baseline is locked.
                    if (g_watch_timer) {
                        dispatch_source_set_timer(g_watch_timer,
                                                  dispatch_time(DISPATCH_TIME_NOW, 600 * NSEC_PER_MSEC),
                                                  600 * NSEC_PER_MSEC,
                                                  150 * NSEC_PER_MSEC);
                    }
                    return;
                }
                // If field became empty (e.g., user pressed Send), commit last observed edit and stop.
                if ([curVal stringByTrimmingCharactersInSet:[NSCharacterSet whitespaceAndNewlineCharacterSet]].length == 0) {
                    quip_stop_correction_watch_internal(g_watch_had_relevant_edit);
                    return;
                }
                if (![curVal isEqualToString:g_watch_latest_text]) {
                    if (g_watch_full_after_paste) {
                        NSUInteger p = 0, s = 0;
                        quip_diff_bounds(g_watch_full_after_paste, curVal, &p, &s);
                        NSUInteger lb = g_watch_full_after_paste.length;
                        NSUInteger la = curVal.length;
                        if (p >= g_watch_dict_end) {
                            // User accepted the pasted dictation and kept typing new text after it: stop AX polling!
                            g_watch_full_after_paste = [curVal copy];
                            g_watch_latest_text = [curVal copy];
                            if (!g_watch_had_relevant_edit && la >= lb + 4) {
                                quip_stop_correction_watch_internal(NO);
                            }
                            return;
                        }
                        if ((lb - s) > g_watch_dict_start) {
                            g_watch_had_relevant_edit = YES;
                        }
                    }
                    g_watch_latest_text = [curVal copy];
                    g_watch_last_change_sec = now;
                } else if (g_watch_had_relevant_edit && g_watch_full_after_paste &&
                           ![curVal isEqualToString:g_watch_full_after_paste] &&
                           (now - g_watch_last_change_sec >= 1.4)) {
                    quip_commit_watch_if_edited();
                }
            }
        });
        g_watch_timer = timer;
        dispatch_resume(timer);
    });
}

// ---------------------------------------------------------------------------
// TinyASR transcript event accumulator (runs on g_asr_queue)
// ---------------------------------------------------------------------------

static void quip_append_words_to_string(NSMutableString *sb, NSArray *words) {
    if (!sb || ![words isKindOfClass:[NSArray class]]) return;
    for (id elem in words) {
        if (![elem isKindOfClass:[NSDictionary class]]) continue;
        NSDictionary *w = (NSDictionary *)elem;
        NSString *txt = w[@"text"];
        if (![txt isKindOfClass:[NSString class]] || txt.length == 0) continue;
        BOOL joinFlag = [w[@"join"] boolValue];
        BOOL needsSpace = sb.length > 0 && !joinFlag &&
            ![txt hasPrefix:@"\n"] && ![sb hasSuffix:@" "] && ![sb hasSuffix:@"\n"];
        if (needsSpace) [sb appendString:@" "];
        [sb appendString:txt];
    }
}

static void quip_apply_tinyasr_events(const char *events_json, BOOL parse_partials) {
    if (!events_json || events_json[0] == '\0' || strcmp(events_json, "[]") == 0) return;
    if (!parse_partials && strstr(events_json, "\"commit\"") == NULL && strstr(events_json, "\"replace\"") == NULL) {
        if (strstr(events_json, "\"partial\"") != NULL) {
            g_last_partial_json = [NSString stringWithUTF8String:events_json];
        }
        return;
    }
    @autoreleasepool {
        NSData *data = [NSData dataWithBytesNoCopy:(void *)events_json length:strlen(events_json) freeWhenDone:NO];
        id parsed = [NSJSONSerialization JSONObjectWithData:data options:0 error:nil];
        if (![parsed isKindOfClass:[NSArray class]]) return;

        for (id item in (NSArray *)parsed) {
            if (![item isKindOfClass:[NSDictionary class]]) continue;
            NSDictionary *ev = (NSDictionary *)item;
            NSString *type = ev[@"type"];
            if ([type isEqualToString:@"commit"]) {
                quip_append_words_to_string(g_committed_text, ev[@"words"]);
                [g_partial_text setString:@""];
                g_last_partial_json = nil;
            } else if ([type isEqualToString:@"replace"]) {
                [g_committed_text setString:@""];
                quip_append_words_to_string(g_committed_text, ev[@"words"]);
                [g_partial_text setString:@""];
                g_last_partial_json = nil;
            } else if ([type isEqualToString:@"partial"]) {
                [g_partial_text setString:@""];
                quip_append_words_to_string(g_partial_text, ev[@"open"]);
                quip_append_words_to_string(g_partial_text, ev[@"tail"]);
                g_last_partial_json = nil;
            }
        }
    }
}

static NSString *quip_build_final_text(void) {
    if (g_committed_text.length == 0 && g_partial_text.length == 0 && g_last_partial_json.length > 0) {
        NSString *pending = g_last_partial_json;
        g_last_partial_json = nil;
        quip_apply_tinyasr_events(pending.UTF8String, YES);
    }
    NSString *src = g_committed_text.length > 0 ? g_committed_text : (g_partial_text ?: @"");
    NSString *res = [src stringByTrimmingCharactersInSet:[NSCharacterSet whitespaceAndNewlineCharacterSet]];
    if ([res hasSuffix:@"..."] && ![res hasSuffix:@"...."]) {
        NSString *trimmed = [[res substringToIndex:res.length - 3] stringByTrimmingCharactersInSet:[NSCharacterSet whitespaceAndNewlineCharacterSet]];
        if (trimmed.length > 0) res = trimmed;
    }
    return res;
}

// ---------------------------------------------------------------------------
// TinyASR model loading, standby hibernation & streaming (on g_asr_queue)
// ---------------------------------------------------------------------------

static void quip_cancel_hibernate_timer_locked(void) {
    if (g_hibernate_timer) {
        dispatch_source_cancel(g_hibernate_timer);
        g_hibernate_timer = NULL;
    }
}

static void quip_set_engine_state(NSString *state, NSString *err) {
    os_unfair_lock_lock(&g_status_lock);
    g_engine_state_name = [state copy] ?: @"standby";
    if (err != nil) g_engine_error = [err copy];
    NSString *snap = g_engine_state_name;
    os_unfair_lock_unlock(&g_status_lock);
    quip_push_event(QUIP_EV_ENGINE_STATE, snap);
}

static void quip_notify_engine_state(void) {
    os_unfair_lock_lock(&g_status_lock);
    NSString *snap = g_engine_state_name ?: @"standby";
    os_unfair_lock_unlock(&g_status_lock);
    quip_push_event(QUIP_EV_ENGINE_STATE, snap);
}

static BOOL quip_unpack_bundled_models_sync(BOOL force) {
    if (!g_models_dir || !g_assets_dir) return NO;
    if (!force && g_bundled_models_unpacked) return YES;
    NSFileManager *fm = [NSFileManager defaultManager];
    [fm createDirectoryAtPath:g_models_dir withIntermediateDirectories:YES attributes:nil error:nil];

    NSArray *pairs = @[
        @[@"en-es-it-pt.tzf.gz", @"en-es-it-pt.tzf"],
        @[@"silero_vad.onnx.gz", @"silero_vad.onnx"],
        @[@"tinylid.bin.gz",     @"tinylid.bin"],
        @[@"tinypar.tpar.gz",    @"tinypar.tpar"]
    ];
    BOOL any_ok = YES;
    for (NSArray *pair in pairs) {
        NSString *src = [g_assets_dir stringByAppendingPathComponent:pair[0]];
        NSString *dst = [g_models_dir stringByAppendingPathComponent:pair[1]];
        NSDictionary *attrs = [fm attributesOfItemAtPath:dst error:nil];
        if (!attrs || [attrs fileSize] < 4096) {
            if ([fm fileExistsAtPath:src]) {
                if (!quip_gunzip_file(src, dst)) {
                    any_ok = NO;
                }
            }
        }
    }
    if (any_ok) {
        g_bundled_models_unpacked = YES;
        os_unfair_lock_lock(&g_status_lock);
        g_cached_ready_pack = nil;
        os_unfair_lock_unlock(&g_status_lock);
    }
    return any_ok;
}

static void quip_close_session_on_asr_queue(void) {
    if (g_session) {
        tinyasr_session_free(g_session);
        g_session = NULL;
    }
    g_session_active = NO;
    g_awaiting_lid = NO;
    g_lid_buf_len = 0;
    g_lid_speech_samples = 0;
    g_last_partial_json = nil;
    g_session_ctx_title = nil;
    g_session_ctx_caption = nil;
    g_session_ctx_desc = nil;
    [g_committed_text setString:@""];
    [g_partial_text setString:@""];
    quip_reset_resampler_on_asr_queue();
    if (g_asr_models && !g_models_frozen) {
        g_models_frozen = quip_freeze_captured_weights();
        quip_rust_trim_mmap_cache(0);
    } else {
        quip_rust_trim_mmap_cache(1024UL * 1024UL);
    }
    quip_trim_malloc_zones();
}

static void quip_destroy_models_on_asr_queue(void) {
    quip_close_session_on_asr_queue();
    if (g_lid_model) {
        tinylid_free(g_lid_model);
        g_lid_model = NULL;
    }
    if (g_asr_models) {
        tinyasr_free(g_asr_models);
        g_asr_models = NULL;
    }
    if (g_weight_arena_fd >= 0) {
        close(g_weight_arena_fd);
        g_weight_arena_fd = -1;
    }
    g_weight_arena_size = 0;
    g_models_frozen = NO;
    g_models_hibernated = NO;
    g_loaded_pack_id = nil;
    os_unfair_lock_lock(&g_status_lock);
    g_has_lid = NO;
    os_unfair_lock_unlock(&g_status_lock);
    quip_rust_trim_mmap_cache(0);
}

static void quip_hibernate_on_asr_queue(void) {
    quip_cancel_hibernate_timer_locked();
    if (g_session_active || g_capturing) return;
    if (g_lid_buf) {
        free(g_lid_buf);
        g_lid_buf = NULL;
        g_lid_buf_cap = 0;
        g_lid_buf_len = 0;
    }
    g_last_partial_json = nil;
    os_unfair_lock_lock(&g_pcm_lock);
    if (g_pcm_ring && !g_capturing) {
        free(g_pcm_ring);
        g_pcm_ring = NULL;
        g_pcm_head = 0;
        g_pcm_tail = 0;
        g_pcm_drain_scheduled = NO;
    }
    os_unfair_lock_unlock(&g_pcm_lock);
    quip_dispose_audio_conv_on_asr_queue();

    if (g_asr_models) {
        if (!g_models_frozen) {
            g_models_frozen = quip_freeze_captured_weights();
        }
        if (g_models_frozen) {
            // Stop extra worker threads & release clean weight pages while keeping packed tensors mapped for ~2 ms wake!
            tinyasr_set_threads(g_asr_models, 1);
            quip_advise_frozen_weights(MADV_DONTNEED, NO);
            g_models_hibernated = YES;
            quip_rust_trim_mmap_cache(0);
            quip_trim_malloc_zones();
            quip_log("tinyasr hibernated (fast-wake arena, footprint=%.1fMB)", quip_process_rss_mb());
            quip_set_engine_state(@"standby", nil);
            return;
        }
        quip_destroy_models_on_asr_queue();
    }
    quip_rust_trim_mmap_cache(0);
    quip_trim_malloc_zones();
    quip_log("tinyasr hibernated (footprint=%.1fMB)", quip_process_rss_mb());
    quip_set_engine_state(@"standby", nil);
}

static void quip_schedule_hibernate_on_asr_queue(void) {
    quip_cancel_hibernate_timer_locked();
    os_unfair_lock_lock(&g_cfg_lock);
    int32_t idleSec = g_standby_idle_sec;
    os_unfair_lock_unlock(&g_cfg_lock);
    if (idleSec <= 0) return;

    dispatch_source_t timer = dispatch_source_create(DISPATCH_SOURCE_TYPE_TIMER, 0, 0, g_asr_queue);
    dispatch_source_set_timer(timer, dispatch_time(DISPATCH_TIME_NOW, (int64_t)idleSec * NSEC_PER_SEC), DISPATCH_TIME_FOREVER, 500 * NSEC_PER_MSEC);
    dispatch_source_set_event_handler(timer, ^{
        quip_hibernate_on_asr_queue();
    });
    g_hibernate_timer = timer;
    dispatch_resume(timer);
}

static TinylidModel *quip_load_lid_from_paths(const char *lidC, const char *vadC) {
    size_t lidLen = 0, vadLen = 0;
    uint8_t *lidBytes = quip_read_file_bytes(lidC, &lidLen);
    if (!lidBytes || lidLen == 0) {
        if (lidBytes) free(lidBytes);
        return NULL;
    }
    TinylidModel *lm = tinylid_load(lidBytes, lidLen);
    free(lidBytes);
    if (lm) {
        uint8_t *vadBytes = quip_read_file_bytes(vadC, &vadLen);
        if (vadBytes && vadLen > 0) {
            tinylid_set_vad(lm, vadBytes, vadLen);
        }
        if (vadBytes) free(vadBytes);
        tinylid_set_threads(lm, 1);
    }
    return lm;
}

static BOOL quip_ensure_models_loaded_on_asr_queue(NSString *packId, BOOL needLid) {
    if (g_asr_models && [g_loaded_pack_id isEqualToString:packId]) {
        if (g_models_hibernated) {
            double wakeT0 = quip_monotonic_sec();
            quip_advise_frozen_weights(MADV_WILLNEED, YES);
            tinyasr_set_threads(g_asr_models, quip_asr_threads());
            g_models_hibernated = NO;
            quip_set_engine_state(@"ready", @"");
            quip_log("tinyasr woke %s from standby in %.2f ms (footprint=%.1fMB)",
                     packId.UTF8String, (quip_monotonic_sec() - wakeT0) * 1000.0, quip_process_rss_mb());
        }
        if (needLid && !g_lid_model) {
            const char *lidC = [g_models_dir stringByAppendingPathComponent:@"tinylid.bin"].fileSystemRepresentation;
            const char *vadC = [g_models_dir stringByAppendingPathComponent:@"silero_vad.onnx"].fileSystemRepresentation;
            if (access(lidC, R_OK) == 0) {
                quip_prefetch_file_async(lidC);
                quip_prefetch_file_async(vadC);
                os_unfair_lock_lock(&g_rust_mmap_lock);
                g_capturing_weights = YES;
                os_unfair_lock_unlock(&g_rust_mmap_lock);
                g_lid_model = quip_load_lid_from_paths(lidC, vadC);
                os_unfair_lock_lock(&g_rust_mmap_lock);
                g_capturing_weights = NO;
                os_unfair_lock_unlock(&g_rust_mmap_lock);
                if (g_lid_model) {
                    g_models_frozen = NO;
                    os_unfair_lock_lock(&g_audio_lock);
                    BOOL activeCap = g_capturing;
                    os_unfair_lock_unlock(&g_audio_lock);
                    if (!activeCap) {
                        g_models_frozen = quip_freeze_captured_weights();
                        quip_rust_trim_mmap_cache(0);
                    }
                    os_unfair_lock_lock(&g_status_lock);
                    g_has_lid = YES;
                    os_unfair_lock_unlock(&g_status_lock);
                }
            }
        }
        return YES;
    }

    quip_destroy_models_on_asr_queue();
    quip_unpack_bundled_models_sync(NO);

    NSString *asrPath = [g_models_dir stringByAppendingPathComponent:[NSString stringWithFormat:@"%@.tzf", packId]];
    NSString *vadPath = [g_models_dir stringByAppendingPathComponent:@"silero_vad.onnx"];
    NSString *paraPath = [g_models_dir stringByAppendingPathComponent:@"tinypar.tpar"];
    NSString *lidPath = [g_models_dir stringByAppendingPathComponent:@"tinylid.bin"];

    const char *asrC = asrPath.fileSystemRepresentation;
    const char *vadC = vadPath.fileSystemRepresentation;
    const char *paraC = paraPath.fileSystemRepresentation;
    const char *lidC = lidPath.fileSystemRepresentation;

    BOOL hasVad = (access(vadC, R_OK) == 0);
    BOOL hasParaFile = (access(paraC, R_OK) == 0);
    BOOL hasLidFile = (access(lidC, R_OK) == 0);

    quip_set_engine_state(@"loading", @"");
    double loadT0 = quip_monotonic_sec();

    // Non-blocking parallel kernel NVMe DMA readahead across all model files before CPU unpacking begins.
    quip_prefetch_file_async(asrC);
    if (hasVad) quip_prefetch_file_async(vadC);
    if (hasParaFile) quip_prefetch_file_async(paraC);
    if (needLid && hasLidFile) quip_prefetch_file_async(lidC);

    os_unfair_lock_lock(&g_rust_mmap_lock);
    g_capturing_weights = YES;
    os_unfair_lock_unlock(&g_rust_mmap_lock);

    __block TinylidModel *loadedLid = NULL;
    dispatch_group_t lidGroup = NULL;
    if (needLid && hasLidFile) {
        lidGroup = dispatch_group_create();
        dispatch_group_async(lidGroup, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), ^{
            loadedLid = quip_load_lid_from_paths(lidC, vadC);
        });
    }

    char err[512];
    memset(err, 0, sizeof(err));
    tinyasr_models *m = tinyasr_load_file(asrC, vadC, err, sizeof(err));
    BOOL hasPara = NO;
    if (m && hasParaFile) {
        char perr[256];
        memset(perr, 0, sizeof(perr));
        if (tinyasr_set_para_file(m, paraC, perr, sizeof(perr))) {
            hasPara = YES;
        }
    }
    if (lidGroup) {
        dispatch_group_wait(lidGroup, DISPATCH_TIME_FOREVER);
    }

    os_unfair_lock_lock(&g_rust_mmap_lock);
    g_capturing_weights = NO;
    os_unfair_lock_unlock(&g_rust_mmap_lock);

    if (!m) {
        if (loadedLid) tinylid_free(loadedLid);
        quip_rust_trim_mmap_cache(0);
        quip_set_engine_state(@"error", [NSString stringWithUTF8String:err[0] ? err : "Falha ao carregar TinyASR"]);
        return NO;
    }

    uint32_t asrThreads = quip_asr_threads();
    tinyasr_set_threads(m, asrThreads);

    g_asr_models = m;
    g_lid_model = loadedLid;
    g_loaded_pack_id = [packId copy];
    g_models_hibernated = NO;

    os_unfair_lock_lock(&g_audio_lock);
    BOOL activeCap = g_capturing;
    os_unfair_lock_unlock(&g_audio_lock);
    if (!activeCap) {
        g_models_frozen = quip_freeze_captured_weights();
        quip_rust_trim_mmap_cache(0);
        quip_trim_malloc_zones();
    } else {
        // Defer ~27ms freeze until utterance closes so an in-progress cold-start dictation opens immediately.
        g_models_frozen = NO;
    }

    NSMutableArray<NSString *> *langs = [NSMutableArray array];
    uint32_t lc = tinyasr_lang_count(m);
    for (uint32_t i = 0; i < lc; i++) {
        const char *code = tinyasr_lang(m, i);
        if (code) [langs addObject:[NSString stringWithUTF8String:code]];
    }
    NSString *langsStr = [langs componentsJoinedByString:@","];
    BOOL hasLid = (g_lid_model != NULL);

    os_unfair_lock_lock(&g_status_lock);
    g_has_vad = hasVad;
    g_has_para = hasPara;
    g_has_lid = hasLid;
    g_supported_langs = langsStr;
    g_engine_state_name = @"ready";
    g_engine_error = @"";
    os_unfair_lock_unlock(&g_status_lock);
    quip_log("tinyasr loaded %s in %.1f ms (vad=%d para=%d lid=%d frozen=%d rss=%.1fMB)",
             packId.UTF8String, (quip_monotonic_sec() - loadT0) * 1000.0,
             hasVad ? 1 : 0, hasPara ? 1 : 0, hasLid ? 1 : 0, g_models_frozen ? 1 : 0, quip_process_rss_mb());
    quip_notify_engine_state();
    return YES;
}

static void quip_apply_bias_to_session(void) {
    if (!g_session) return;
    os_unfair_lock_lock(&g_cfg_lock);
    NSString *title = g_bias_title ?: @"";
    NSString *caption = g_bias_caption ?: @"";
    NSString *desc = g_bias_desc ?: @"";
    os_unfair_lock_unlock(&g_cfg_lock);

    // Also blend live focused-field context (captured off-main-thread on g_aux_queue) with 0ms HUD cost!
    os_unfair_lock_lock(&g_focus_lock);
    NSString *livePrefix = g_focus_prefix.length > 200
        ? [g_focus_prefix substringFromIndex:g_focus_prefix.length - 200]
        : (g_focus_prefix ?: @"");
    os_unfair_lock_unlock(&g_focus_lock);

    NSString *mergedDesc = desc;
    if (livePrefix.length > 0) {
        mergedDesc = desc.length > 0 ? [NSString stringWithFormat:@"%@ %@", livePrefix, desc] : livePrefix;
    }

    // Skip rebuilding TinyASR's ContextGraph (~3.43 ms/call) when context strings match what is already applied!
    if (g_session_ctx_title &&
        [g_session_ctx_title isEqualToString:title] &&
        [g_session_ctx_caption isEqualToString:caption] &&
        [g_session_ctx_desc isEqualToString:mergedDesc]) {
        return;
    }
    g_session_ctx_title = [title copy];
    g_session_ctx_caption = [caption copy];
    g_session_ctx_desc = [mergedDesc copy];

    const char *ct = title.length > 0 ? title.UTF8String : NULL;
    const char *cc = caption.length > 0 ? caption.UTF8String : NULL;
    const char *cd = mergedDesc.length > 0 ? mergedDesc.UTF8String : NULL;
    if (ct || cc || cd) {
        tinyasr_session_set_context(g_session, ct, cd, cc, 1.5f);
    }
}

static void quip_promote_lid_on_asr_queue(void) {
    g_awaiting_lid = NO;
    NSString *chosen = @"pt";
    if (g_lid_model && g_lid_buf && g_lid_buf_len > 0) {
        char langOut[32];
        memset(langOut, 0, sizeof(langOut));
        float prob = 0.0f;
        os_unfair_lock_lock(&g_status_lock);
        NSString *langsCopy = [g_supported_langs copy];
        os_unfair_lock_unlock(&g_status_lock);
        const char *cands = langsCopy.length > 0 ? langsCopy.UTF8String : "pt,en";
        int32_t rc = tinylid_detect(g_lid_model, g_lid_buf, g_lid_buf_len, cands, langOut, sizeof(langOut), &prob);
        if (rc == 1 && langOut[0] != '\0') {
            chosen = [NSString stringWithUTF8String:langOut];
        }
        // Keep g_lid_model warm alongside g_asr_models until standby hibernate so back-to-back AUTO utterances skip disk reload.
    }
    g_session_lang = chosen;
    char err[256];
    memset(err, 0, sizeof(err));
    // low_cpu=1: greedy mid-sentence refresh + 10s EOU window (much lower peak RAM), full beam=4 on final commits!
    g_session = tinyasr_session_new(g_asr_models, chosen.UTF8String, quip_monotonic_sec, 4, 1, err, sizeof(err));
    if (g_session) {
        quip_apply_bias_to_session();
        if (g_lid_buf && g_lid_buf_len > 0) {
            double t0 = quip_monotonic_sec();
            const char *ev = tinyasr_session_push(g_session, g_lid_buf, g_lid_buf_len);
            g_inference_sec += (quip_monotonic_sec() - t0);
            quip_apply_tinyasr_events(ev, NO);
        }
    }
    g_lid_buf_len = 0;
}

static void quip_push_pcm_on_asr_queue(const float *samples, size_t count, uint64_t token) {
    if (!g_session_active || token != g_capture_token || count == 0 || !g_asr_models) return;
    g_total_samples += count;

    if (g_awaiting_lid) {
        if (g_lid_buf_len + count > g_lid_buf_cap) {
            size_t newCap = (g_lid_buf_len + count) * 2;
            if (newCap < 24000) newCap = 24000;
            g_lid_buf = (float *)realloc(g_lid_buf, newCap * sizeof(float));
            g_lid_buf_cap = newCap;
        }
        if (g_lid_buf) {
            memcpy(g_lid_buf + g_lid_buf_len, samples, count * sizeof(float));
            g_lid_buf_len += count;
        }
        double sq = 0.0;
        for (size_t i = 0; i < count; i++) sq += (double)samples[i] * (double)samples[i];
        if (sqrt(sq / (double)count) >= 0.012) {
            g_lid_speech_samples += count;
        }
        if ((g_lid_speech_samples >= 7680 && g_lid_buf_len >= 10240) || g_lid_buf_len >= 16000) {
            quip_promote_lid_on_asr_queue();
        }
        return;
    }

    if (g_session) {
        double t0 = quip_monotonic_sec();
        const char *ev = tinyasr_session_push(g_session, samples, count);
        g_inference_sec += (quip_monotonic_sec() - t0);
        quip_apply_tinyasr_events(ev, NO);
    }
}

// 25-tap Blackman-windowed sinc lowpass FIR for exact 48 kHz -> 16 kHz (3:1) decimation.
// Passband: -0.00 dB @ 1 kHz, -0.34 dB @ 4 kHz; stopband: -55.1 dB @ 12 kHz, -83.7 dB @ 16 kHz.
static const float kQuipFir48To16[QUIP_FIR_TAPS] = {
    0.00000000f, -0.00014792f, 0.00000000f, 0.00190105f, 0.00491887f,
    0.00310948f, -0.01060112f, -0.03056272f, -0.02946488f, 0.02536045f,
    0.13515728f, 0.25034494f, 0.29996916f, 0.25034494f, 0.13515728f,
    0.02536045f, -0.02946488f, -0.03056272f, -0.01060112f, 0.00310948f,
    0.00491887f, 0.00190105f, 0.00000000f, -0.00014792f, 0.00000000f
};

static void quip_reset_resampler_on_asr_queue(void) {
    memset(g_fir_hist, 0, sizeof(g_fir_hist));
    g_fir_hist_len = 0;
    g_fir_phase = 0;
    g_lin_pos = 0.0;
    g_lin_prev = 0.0f;
    g_lin_has_prev = NO;
    if (g_audio_conv) {
        AudioConverterReset(g_audio_conv);
    }
}

static void quip_dispose_audio_conv_on_asr_queue(void) {
    if (g_audio_conv) {
        AudioConverterDispose(g_audio_conv);
        g_audio_conv = NULL;
    }
    g_audio_conv_in_sr = 0.0;
}

typedef struct {
    const float *data;
    UInt32       frames;
    UInt32       pos;
} QuipConvFeed;

#define QUIP_CONV_NEED_MORE ((OSStatus)'more')

static OSStatus quip_conv_input_cb(AudioConverterRef conv,
                                   UInt32 *ioNumberDataPackets,
                                   AudioBufferList *ioData,
                                   AudioStreamPacketDescription **outDesc,
                                   void *inUserData) {
    (void)conv; (void)outDesc;
    QuipConvFeed *feed = (QuipConvFeed *)inUserData;
    UInt32 avail = feed->frames - feed->pos;
    if (avail == 0) {
        // Return a custom non-zero status so AudioConverter keeps its polyphase filter state alive across chunks.
        *ioNumberDataPackets = 0;
        ioData->mBuffers[0].mDataByteSize = 0;
        ioData->mBuffers[0].mData = NULL;
        return QUIP_CONV_NEED_MORE;
    }
    UInt32 give = *ioNumberDataPackets < avail ? *ioNumberDataPackets : avail;
    ioData->mBuffers[0].mNumberChannels = 1;
    ioData->mBuffers[0].mDataByteSize = give * sizeof(float);
    ioData->mBuffers[0].mData = (void *)(feed->data + feed->pos);
    feed->pos += give;
    *ioNumberDataPackets = give;
    return noErr;
}

static size_t quip_resample_to_16k_on_asr_queue(const float *inPcm, size_t inCount,
                                                double inSr, float *outPcm, size_t outCap) {
    if (!inPcm || inCount == 0 || !outPcm || outCap == 0) return 0;
    if (fabs(inSr - 16000.0) < 1.0) {
        size_t n = inCount < outCap ? inCount : outCap;
        memcpy(outPcm, inPcm, n * sizeof(float));
        return n;
    }
    if (fabs(inSr - 48000.0) < 1.0) {
        // Streaming phase-continuous 25-tap FIR decimation (0 heap allocs).
        const uint32_t H = QUIP_FIR_TAPS - 1;
        float work[4096 + QUIP_FIR_TAPS];
        uint32_t total = g_fir_hist_len;
        if (total > H) total = H;
        if (total > 0) memcpy(work, g_fir_hist, (size_t)total * sizeof(float));
        size_t maxCopy = (sizeof(work) / sizeof(float)) - total;
        size_t take = inCount < maxCopy ? inCount : maxCopy;
        memcpy(work + total, inPcm, take * sizeof(float));
        total += (uint32_t)take;

        size_t outN = 0;
        uint32_t idx = g_fir_phase;
        while (idx + QUIP_FIR_TAPS <= total && outN < outCap) {
            float acc = 0.0f;
            const float *w = work + idx;
            for (int k = 0; k < QUIP_FIR_TAPS; k++) {
                acc += w[k] * kQuipFir48To16[k];
            }
            outPcm[outN++] = acc;
            idx += 3u;
        }
        uint32_t consumed = (idx > 0 && idx <= total) ? idx : 0;
        uint32_t keep = total > consumed ? (total - consumed) : 0;
        if (keep > H) {
            consumed = total - H;
            keep = H;
        }
        if (keep > 0) {
            memmove(g_fir_hist, work + consumed, (size_t)keep * sizeof(float));
        }
        g_fir_hist_len = keep;
        g_fir_phase = (idx >= consumed) ? (idx - consumed) : 0;
        return outN;
    }

    // Arbitrary sample rates (44.1 kHz AirPods, 96 kHz USB interface, etc.): high-quality CoreAudio AudioConverter.
    if (!g_audio_conv || fabs(g_audio_conv_in_sr - inSr) >= 1.0) {
        quip_dispose_audio_conv_on_asr_queue();
        AudioStreamBasicDescription inFmt = {0}, outFmt = {0};
        inFmt.mSampleRate = inSr;
        inFmt.mFormatID = kAudioFormatLinearPCM;
        inFmt.mFormatFlags = kAudioFormatFlagIsFloat | kAudioFormatFlagIsPacked;
        inFmt.mBytesPerPacket = sizeof(float); inFmt.mFramesPerPacket = 1;
        inFmt.mBytesPerFrame = sizeof(float); inFmt.mChannelsPerFrame = 1; inFmt.mBitsPerChannel = 32;
        outFmt = inFmt;
        outFmt.mSampleRate = 16000.0;
        AudioConverterRef conv = NULL;
        if (AudioConverterNew(&inFmt, &outFmt, &conv) == noErr && conv) {
            UInt32 q = kAudioConverterQuality_High;
            AudioConverterSetProperty(conv, kAudioConverterSampleRateConverterQuality, sizeof(q), &q);
            g_audio_conv = conv;
            g_audio_conv_in_sr = inSr;
        }
    }
    if (g_audio_conv) {
        QuipConvFeed feed = { .data = inPcm, .frames = (UInt32)inCount, .pos = 0 };
        AudioBufferList abl;
        abl.mNumberBuffers = 1;
        abl.mBuffers[0].mNumberChannels = 1;
        abl.mBuffers[0].mData = outPcm;
        abl.mBuffers[0].mDataByteSize = (UInt32)(outCap * sizeof(float));
        UInt32 outPackets = (UInt32)outCap;
        OSStatus st = AudioConverterFillComplexBuffer(g_audio_conv, quip_conv_input_cb, &feed, &outPackets, &abl, NULL);
        if (st == noErr || st == QUIP_CONV_NEED_MORE || st == kAudioConverterErr_InvalidInputSize) {
            return (size_t)outPackets;
        }
    }

    // Fallback linear phase-continuous resampler if AudioConverter fails.
    double ratio = inSr / 16000.0;
    size_t outN = 0;
    double pos = g_lin_pos;
    while (pos < (double)(inCount - 1) && outN < outCap) {
        size_t i0 = pos < 0.0 ? 0 : (size_t)pos;
        double frac = pos < 0.0 ? (pos + 1.0) : (pos - (double)i0);
        float s0 = (pos < 0.0 && g_lin_has_prev) ? g_lin_prev : inPcm[i0];
        float s1 = (pos < 0.0) ? inPcm[0] : inPcm[i0 + 1];
        outPcm[outN++] = (float)((double)s0 + ((double)s1 - (double)s0) * frac);
        pos += ratio;
    }
    g_lin_pos = pos - (double)inCount;
    g_lin_prev = inPcm[inCount - 1];
    g_lin_has_prev = YES;
    return outN;
}

static void quip_drain_pcm_ring_on_asr_queue(uint64_t token) {
    // Log first hardware PCM arrival off the real-time CoreAudio thread (zero I/O in IOProc).
    if (atomic_load_explicit(&g_hal_first_pcm_seen, memory_order_acquire) &&
        !atomic_exchange_explicit(&g_hal_first_pcm_logged, true, memory_order_acq_rel)) {
        double fpSec = atomic_load_explicit(&g_hal_first_pcm_sec, memory_order_relaxed);
        uint32_t fpFrames = atomic_load_explicit(&g_hal_first_pcm_frames, memory_order_relaxed);
        os_unfair_lock_lock(&g_audio_lock);
        double pttStart = g_ptt_down_sec;
        os_unfair_lock_unlock(&g_audio_lock);
        if (pttStart > 0.0 && fpSec >= pttStart) {
            quip_log("audio_first_pcm in %.1f ms (%u native frames)", (fpSec - pttStart) * 1000.0, fpFrames);
        }
    }

    // Drain contiguous chunks from the SPSC ring and resample to 16 kHz into stack buffers (0 heap allocs!).
    float rawChunk[4096];
    float pcm16k[4096];
    for (;;) {
        uint32_t take = 0;
        double inSr = 48000.0;
        os_unfair_lock_lock(&g_pcm_lock);
        if (!g_pcm_ring || g_pcm_token != token) {
            g_pcm_drain_scheduled = NO;
            os_unfair_lock_unlock(&g_pcm_lock);
            return;
        }
        uint32_t avail = g_pcm_tail - g_pcm_head;
        if (avail == 0) {
            g_pcm_drain_scheduled = NO;
            os_unfair_lock_unlock(&g_pcm_lock);
            return;
        }
        inSr = g_pcm_sample_rate > 0.0 ? g_pcm_sample_rate : 48000.0;
        // Clamp input chunk when upsampling (e.g. 8 kHz Bluetooth HFP) so output never overflows pcm16k[4096].
        uint32_t maxTake = (inSr < 16000.0) ? (uint32_t)(3840.0 * (inSr / 16000.0)) : 4096u;
        if (maxTake < 1u) maxTake = 1u;
        take = avail > maxTake ? maxTake : avail;
        uint32_t mask = QUIP_PCM_RING_CAP - 1u;
        uint32_t pos = g_pcm_head & mask;
        uint32_t first = QUIP_PCM_RING_CAP - pos;
        if (first >= take) {
            memcpy(rawChunk, g_pcm_ring + pos, (size_t)take * sizeof(float));
        } else {
            memcpy(rawChunk, g_pcm_ring + pos, (size_t)first * sizeof(float));
            memcpy(rawChunk + first, g_pcm_ring, (size_t)(take - first) * sizeof(float));
        }
        g_pcm_head += take;
        os_unfair_lock_unlock(&g_pcm_lock);

        size_t n16 = quip_resample_to_16k_on_asr_queue(rawChunk, (size_t)take, inSr, pcm16k, 4096);
        if (n16 > 0) {
            @autoreleasepool {
                quip_push_pcm_on_asr_queue(pcm16k, n16, token);
            }
        }
    }
}

static void quip_begin_capture_activity(void) {
    os_unfair_lock_lock(&g_act_lock);
    if (!g_capture_activity) {
        g_capture_activity = [[NSProcessInfo processInfo]
            beginActivityWithOptions:(NSActivityUserInitiated | NSActivityLatencyCritical)
                              reason:@"Quip active voice dictation and fluid HUD"];
    }
    os_unfair_lock_unlock(&g_act_lock);
}

static void quip_end_capture_activity(void) {
    os_unfair_lock_lock(&g_act_lock);
    id<NSObject> act = g_capture_activity;
    g_capture_activity = nil;
    os_unfair_lock_unlock(&g_act_lock);
    if (act) {
        [[NSProcessInfo processInfo] endActivity:act];
    }
}

// ---------------------------------------------------------------------------
// Direct CoreAudio HAL IOProc capture (~1.5 ms start / ~2.5 ms first PCM, RT-safe!)
// ---------------------------------------------------------------------------

static inline float quip_decode_pcm_sample(const uint8_t *p, BOOL isFloat, UInt32 bits,
                                           UInt32 sampleStride, BOOL isAlignedHigh) {
    if (isFloat && bits == 32) {
        float v;
        memcpy(&v, p, sizeof(v));
        return v;
    }
    if (!isFloat && bits == 16) {
        int16_t v;
        memcpy(&v, p, sizeof(v));
        return (float)v / 32768.0f;
    }
    if (!isFloat && bits == 24) {
        if (sampleStride == 4) {
            int32_t v;
            memcpy(&v, p, sizeof(v));
            if (isAlignedHigh) {
                return (float)((double)v / 2147483648.0);
            }
            int32_t s24 = (v << 8) >> 8;
            return (float)((double)s24 / 8388608.0);
        }
        int32_t s24 = ((int32_t)p[0]) | ((int32_t)p[1] << 8) | ((int32_t)(int8_t)p[2] << 16);
        return (float)((double)s24 / 8388608.0);
    }
    if (!isFloat && bits == 32) {
        int32_t v;
        memcpy(&v, p, sizeof(v));
        return (float)((double)v / 2147483648.0);
    }
    return 0.0f;
}

static OSStatus quip_hal_input_cb(AudioObjectID inDevice,
                                  const AudioTimeStamp *inNow,
                                  const AudioBufferList *inInputData,
                                  const AudioTimeStamp *inInputTime,
                                  AudioBufferList *outOutputData,
                                  const AudioTimeStamp *inOutputTime,
                                  void *inClientData) {
    (void)inDevice; (void)inNow; (void)inInputTime; (void)outOutputData; (void)inOutputTime; (void)inClientData;
    if (!atomic_load_explicit(&g_capturing, memory_order_acquire)) return noErr;
    uint64_t activeTok = atomic_load_explicit(&g_hal_active_token, memory_order_acquire);
    if (activeTok == 0 || !inInputData || inInputData->mNumberBuffers == 0) return noErr;

    double sr = atomic_load_explicit(&g_hal_sample_rate, memory_order_relaxed);
    if (sr <= 0.0) sr = 48000.0;
    BOOL isFloat = (g_hal_format_flags & kAudioFormatFlagIsFloat) != 0;
    BOOL isAlignedHigh = (g_hal_format_flags & kAudioFormatFlagIsAlignedHigh) != 0;
    UInt32 bits = g_hal_bits_per_channel;
    BOOL nonInterleaved = g_hal_is_non_interleaved;
    UInt32 numBufs = inInputData->mNumberBuffers;
    const AudioBuffer *b0 = &inInputData->mBuffers[0];
    if (!b0->mData || b0->mDataByteSize == 0) return noErr;

    UInt32 ch0 = b0->mNumberChannels > 0 ? b0->mNumberChannels : (g_hal_channels > 0 ? g_hal_channels : 1);
    UInt32 bytesPerSample = bits > 0 ? (bits / 8u) : (UInt32)sizeof(float);
    if (bytesPerSample == 0) return noErr;
    UInt32 frameBytes = g_hal_bytes_per_frame > 0
        ? g_hal_bytes_per_frame
        : (nonInterleaved ? bytesPerSample : (bytesPerSample * ch0));
    if (frameBytes == 0) return noErr;
    UInt32 sampleStride = nonInterleaved ? frameBytes : (frameBytes / ch0);
    if (sampleStride == 0) sampleStride = bytesPerSample;
    UInt32 totalFrames = b0->mDataByteSize / frameBytes;
    if (totalFrames == 0) return noErr;

    if (!atomic_exchange_explicit(&g_hal_first_pcm_seen, true, memory_order_acq_rel)) {
        atomic_store_explicit(&g_hal_first_pcm_sec, quip_monotonic_sec(), memory_order_relaxed);
        atomic_store_explicit(&g_hal_first_pcm_frames, totalFrames, memory_order_relaxed);
    }

    float mono[4096];
    UInt32 offset = 0;
    BOOL needDispatch = NO;
    uint32_t batchFrames = (uint32_t)llround((double)QUIP_ASR_BATCH_FRAMES * (sr / 16000.0));
    if (batchFrames < 256u) batchFrames = 256u;

    while (offset < totalFrames) {
        UInt32 n = (totalFrames - offset) > 4096u ? 4096u : (totalFrames - offset);
        if (nonInterleaved) {
            float inv = 1.0f / (float)numBufs;
            for (UInt32 i = 0; i < n; i++) mono[i] = 0.0f;
            for (UInt32 bi = 0; bi < numBufs; bi++) {
                const AudioBuffer *b = &inInputData->mBuffers[bi];
                if (!b->mData) continue;
                const uint8_t *base = ((const uint8_t *)b->mData) + (size_t)offset * sampleStride;
                if (isFloat && bits == 32 && sampleStride == sizeof(float)) {
                    const float *src = (const float *)base;
                    for (UInt32 i = 0; i < n; i++) mono[i] += src[i];
                } else {
                    for (UInt32 i = 0; i < n; i++) {
                        mono[i] += quip_decode_pcm_sample(base + (size_t)i * sampleStride, isFloat, bits, sampleStride, isAlignedHigh);
                    }
                }
            }
            if (numBufs > 1) {
                for (UInt32 i = 0; i < n; i++) mono[i] *= inv;
            }
        } else {
            float inv = 1.0f / (float)ch0;
            const uint8_t *base = ((const uint8_t *)b0->mData) + (size_t)offset * frameBytes;
            if (isFloat && bits == 32 && sampleStride == sizeof(float)) {
                const float *src = (const float *)base;
                if (ch0 == 1) {
                    memcpy(mono, src, (size_t)n * sizeof(float));
                } else {
                    for (UInt32 i = 0; i < n; i++) {
                        float acc = 0.0f;
                        for (UInt32 c = 0; c < ch0; c++) acc += src[i * ch0 + c];
                        mono[i] = acc * inv;
                    }
                }
            } else {
                for (UInt32 i = 0; i < n; i++) {
                    const uint8_t *fp = base + (size_t)i * frameBytes;
                    float acc = 0.0f;
                    for (UInt32 c = 0; c < ch0; c++) {
                        acc += quip_decode_pcm_sample(fp + (size_t)c * sampleStride, isFloat, bits, sampleStride, isAlignedHigh);
                    }
                    mono[i] = acc * inv;
                }
            }
        }

        quip_update_wave_bars_from_pcm(mono, (size_t)n, sr);

        os_unfair_lock_lock(&g_pcm_lock);
        if (g_pcm_ring && g_pcm_token == activeTok) {
            uint32_t freeSpace = QUIP_PCM_RING_CAP - (g_pcm_tail - g_pcm_head);
            uint32_t put = n < freeSpace ? n : freeSpace;
            if (put > 0) {
                uint32_t mask = QUIP_PCM_RING_CAP - 1u;
                uint32_t pos = g_pcm_tail & mask;
                uint32_t first = QUIP_PCM_RING_CAP - pos;
                if (first >= put) {
                    memcpy(g_pcm_ring + pos, mono, (size_t)put * sizeof(float));
                } else {
                    memcpy(g_pcm_ring + pos, mono, (size_t)first * sizeof(float));
                    memcpy(g_pcm_ring, mono + first, (size_t)(put - first) * sizeof(float));
                }
                g_pcm_tail += put;
                uint32_t avail = g_pcm_tail - g_pcm_head;
                if (!g_pcm_drain_scheduled && avail >= batchFrames) {
                    g_pcm_drain_scheduled = YES;
                    needDispatch = YES;
                }
            }
        }
        os_unfair_lock_unlock(&g_pcm_lock);
        offset += n;
    }

    if (needDispatch && g_asr_queue) {
        dispatch_async(g_asr_queue, ^{
            quip_drain_pcm_ring_on_asr_queue(activeTok);
        });
    }
    return noErr;
}

static AudioDeviceID quip_resolve_input_device_id(NSString *micUid) {
    if (micUid.length > 0) {
        CFStringRef uidRef = (__bridge CFStringRef)micUid;
        AudioDeviceID dev = kAudioObjectUnknown;
        UInt32 sz = sizeof(dev);
        AudioObjectPropertyAddress pa = {
            kAudioHardwarePropertyDeviceForUID,
            kAudioObjectPropertyScopeGlobal,
            kAudioObjectPropertyElementMain
        };
        AudioValueTranslation tr = { &uidRef, sizeof(uidRef), &dev, sizeof(dev) };
        UInt32 trSz = sizeof(tr);
        if (AudioObjectGetPropertyData(kAudioObjectSystemObject, &pa, 0, NULL, &trSz, &tr) == noErr &&
            dev != kAudioObjectUnknown) {
            return dev;
        }
        (void)sz;
    }
    AudioDeviceID defDev = kAudioObjectUnknown;
    UInt32 sz = sizeof(defDev);
    AudioObjectPropertyAddress defProp = {
        kAudioHardwarePropertyDefaultInputDevice,
        kAudioObjectPropertyScopeGlobal,
        kAudioObjectPropertyElementMain
    };
    if (AudioObjectGetPropertyData(kAudioObjectSystemObject, &defProp, 0, NULL, &sz, &defDev) == noErr) {
        return defDev;
    }
    return kAudioObjectUnknown;
}

static void quip_hal_dispose_on_audio_queue(void) {
    atomic_store_explicit(&g_hal_active_token, 0, memory_order_release);
    if (g_hal_dev != kAudioObjectUnknown && g_hal_proc_id) {
        AudioDeviceStop(g_hal_dev, g_hal_proc_id);
        AudioDeviceDestroyIOProcID(g_hal_dev, g_hal_proc_id);
    }
    g_hal_proc_id = NULL;
    g_hal_dev = kAudioObjectUnknown;
    g_hal_device_uid = nil;
}

static OSStatus quip_default_input_changed_cb(AudioObjectID obj,
                                              UInt32 numAddrs,
                                              const AudioObjectPropertyAddress *addrs,
                                              void *ctx) {
    (void)obj; (void)numAddrs; (void)addrs; (void)ctx;
    if (!g_audio_queue) return noErr;
    dispatch_async(g_audio_queue, ^{
        os_unfair_lock_lock(&g_cfg_lock);
        NSString *wantUid = [g_selected_mic_uid copy] ?: @"";
        os_unfair_lock_unlock(&g_cfg_lock);
        // Only recycle prepared default device when idle so live dictation never glitches.
        if (wantUid.length == 0 && !atomic_load_explicit(&g_capturing, memory_order_acquire)) {
            quip_hal_dispose_on_audio_queue();
        }
    });
    return noErr;
}

static BOOL quip_hal_ensure_on_audio_queue(NSString *micUid) {
    NSString *wantUid = micUid ?: @"";
    if (!g_hal_default_listener_installed) {
        AudioObjectPropertyAddress defProp = {
            kAudioHardwarePropertyDefaultInputDevice,
            kAudioObjectPropertyScopeGlobal,
            kAudioObjectPropertyElementMain
        };
        if (AudioObjectAddPropertyListener(kAudioObjectSystemObject, &defProp, quip_default_input_changed_cb, NULL) == noErr) {
            g_hal_default_listener_installed = YES;
        }
    }
    AudioDeviceID dev = quip_resolve_input_device_id(wantUid);
    if (dev == kAudioObjectUnknown) {
        quip_log("HAL resolve input device failed (uid=%s)", wantUid.UTF8String);
        return NO;
    }
    if (g_hal_proc_id && g_hal_dev == dev && g_hal_device_uid && [g_hal_device_uid isEqualToString:wantUid]) {
        return YES;
    }
    quip_hal_dispose_on_audio_queue();

    AudioStreamBasicDescription fmt = {0};
    UInt32 fsz = sizeof(fmt);
    AudioObjectPropertyAddress fmtProp = {
        kAudioDevicePropertyStreamFormat,
        kAudioDevicePropertyScopeInput,
        kAudioObjectPropertyElementMain
    };
    if (AudioObjectGetPropertyData(dev, &fmtProp, 0, NULL, &fsz, &fmt) != noErr || fmt.mSampleRate <= 0.0) {
        Float64 sr = 0.0;
        UInt32 ssz = sizeof(sr);
        AudioObjectPropertyAddress srProp = {
            kAudioDevicePropertyNominalSampleRate,
            kAudioDevicePropertyScopeInput,
            kAudioObjectPropertyElementMain
        };
        if (AudioObjectGetPropertyData(dev, &srProp, 0, NULL, &ssz, &sr) == noErr && sr > 0.0) {
            fmt.mSampleRate = sr;
            fmt.mFormatFlags = kAudioFormatFlagIsFloat;
            fmt.mBitsPerChannel = 32;
            fmt.mChannelsPerFrame = 1;
            fmt.mBytesPerFrame = sizeof(float);
        } else {
            quip_log("HAL query stream format failed for dev=%u", (unsigned)dev);
            return NO;
        }
    }

    AudioDeviceIOProcID procId = NULL;
    OSStatus st = AudioDeviceCreateIOProcID(dev, quip_hal_input_cb, NULL, &procId);
    if (st != noErr || !procId) {
        quip_log("AudioDeviceCreateIOProcID failed: %d (dev=%u)", (int)st, (unsigned)dev);
        return NO;
    }
    g_hal_dev = dev;
    g_hal_proc_id = procId;
    g_hal_device_uid = [wantUid copy];
    atomic_store_explicit(&g_hal_sample_rate, fmt.mSampleRate, memory_order_release);
    g_hal_channels = fmt.mChannelsPerFrame > 0 ? fmt.mChannelsPerFrame : 1;
    g_hal_format_flags = fmt.mFormatFlags;
    g_hal_bytes_per_frame = fmt.mBytesPerFrame > 0 ? fmt.mBytesPerFrame : sizeof(float);
    g_hal_bits_per_channel = fmt.mBitsPerChannel > 0 ? fmt.mBitsPerChannel : 32;
    g_hal_is_non_interleaved = (fmt.mFormatFlags & kAudioFormatFlagIsNonInterleaved) != 0;
    return YES;
}

static void quip_hal_prepare_on_audio_queue(void) {
    if (!g_mic_authorized_cached) {
        if ([AVCaptureDevice authorizationStatusForMediaType:AVMediaTypeAudio] != AVAuthorizationStatusAuthorized) return;
        g_mic_authorized_cached = YES;
    }
    os_unfair_lock_lock(&g_cfg_lock);
    NSString *micUid = [g_selected_mic_uid copy];
    os_unfair_lock_unlock(&g_cfg_lock);
    double t0 = quip_monotonic_sec();
    if (!quip_hal_ensure_on_audio_queue(micUid)) return;
    quip_log("audio_hal prepared in %.1f ms (dev=%u %.0fHz ch=%u)",
             (quip_monotonic_sec() - t0) * 1000.0, (unsigned)g_hal_dev,
             atomic_load_explicit(&g_hal_sample_rate, memory_order_relaxed), (unsigned)g_hal_channels);
}

static void quip_update_wave_bars_from_pcm(const float *pcm, size_t n, double sample_rate) {
    if (n == 0) return;
    size_t step = 1;
    if (sample_rate > 20000.0) {
        long s = llround(sample_rate / 16000.0);
        if (s > 1) step = (size_t)s;
    }
    double sq = 0.0;
    double diff = 0.0;
    float peak = 0.0f;
    float prev = pcm[0];
    size_t count = 0;
    for (size_t i = 0; i < n; i += step) {
        float s = pcm[i];
        float a = fabsf(s);
        if (a > peak) peak = a;
        sq += (double)s * (double)s;
        diff += (double)fabsf(s - prev);
        prev = s;
        count++;
    }
    if (count == 0) return;
    float rms = (float)sqrt(sq / (double)count);
    float flux = (float)(diff / (double)count);
    // Soft noise-gated perceptual compression so conversational voice cleanly drives 0.15..0.95
    float raw = rms * 7.8f + peak * 0.55f;
    float gated = fmaxf(0.0f, raw - 0.055f);
    float target = fminf(1.0f, powf(gated, 0.58f));
    float normFlux = fminf(1.0f, flux * 15.0f);
    double now = quip_monotonic_sec();

    os_unfair_lock_lock(&g_wave_lock);
    g_voice_target = target;
    g_voice_flux = g_voice_flux * 0.45f + normFlux * 0.55f;
    g_voice_last_pcm_sec = now;
    os_unfair_lock_unlock(&g_wave_lock);
}

static void quip_start_audio_capture_internal(void) {
    os_unfair_lock_lock(&g_audio_lock);
    if (atomic_load_explicit(&g_capturing, memory_order_relaxed)) {
        os_unfair_lock_unlock(&g_audio_lock);
        return;
    }
    uint64_t token = ++g_capture_token;
    g_ptt_down_sec = quip_monotonic_sec();
    atomic_store_explicit(&g_capturing, true, memory_order_release);
    atomic_store_explicit(&g_hal_first_pcm_seen, false, memory_order_release);
    atomic_store_explicit(&g_hal_first_pcm_logged, false, memory_order_release);
    os_unfair_lock_unlock(&g_audio_lock);

    // Pre-reset ring buffer before CoreAudio HAL starts so the very first ~2ms callback lands cleanly!
    os_unfair_lock_lock(&g_pcm_lock);
    if (!g_pcm_ring) {
        g_pcm_ring = (float *)malloc((size_t)QUIP_PCM_RING_CAP * sizeof(float));
    }
    g_pcm_head = 0;
    g_pcm_tail = 0;
    g_pcm_token = token;
    double halSrInit = atomic_load_explicit(&g_hal_sample_rate, memory_order_acquire);
    g_pcm_sample_rate = halSrInit > 0.0 ? halSrInit : 48000.0;
    g_pcm_drain_scheduled = NO;
    os_unfair_lock_unlock(&g_pcm_lock);

    // Reset liquid wave state and wake Blood UI IMMEDIATELY at t=0 BEFORE any IPC!
    double now = quip_monotonic_sec();
    os_unfair_lock_lock(&g_wave_lock);
    memset(g_wave_bars, 0, sizeof(g_wave_bars));
    g_voice_target = 0.0f;
    g_voice_flux = 0.0f;
    g_voice_env = 0.0f;
    g_wave_last_tick_sec = now;
    g_voice_last_pcm_sec = now;
    g_live_preview = @"";
    os_unfair_lock_unlock(&g_wave_lock);
    quip_push_event(QUIP_EV_PTT_DOWN, @"");

    os_unfair_lock_lock(&g_cfg_lock);
    NSString *packId = [g_pack_id copy];
    NSString *langMode = [g_lang_mode copy];
    NSString *micUid = [g_selected_mic_uid copy];
    int32_t soundCues = g_sound_cues;
    os_unfair_lock_unlock(&g_cfg_lock);

    // Dispatch direct CoreAudio HAL start FIRST at t=0 (~1.5 ms start / ~2.5 ms first PCM!).
    dispatch_async(g_audio_queue, ^{
        os_unfair_lock_lock(&g_audio_lock);
        BOOL stillActive = atomic_load_explicit(&g_capturing, memory_order_relaxed) && (g_capture_token == token);
        double pttStart = g_ptt_down_sec;
        os_unfair_lock_unlock(&g_audio_lock);
        if (!stillActive) return;

        if (!g_mic_authorized_cached) {
            if ([AVCaptureDevice authorizationStatusForMediaType:AVMediaTypeAudio] != AVAuthorizationStatusAuthorized) {
                quip_log("audio_start aborted: mic permission not authorized");
                os_unfair_lock_lock(&g_audio_lock);
                if (g_capture_token == token) atomic_store_explicit(&g_capturing, false, memory_order_release);
                os_unfair_lock_unlock(&g_audio_lock);
                quip_end_capture_activity();
                quip_bridge_set_tray_state(0);
                quip_push_event(QUIP_EV_PTT_CANCEL, @"Permissao de microfone pendente");
                return;
            }
            g_mic_authorized_cached = YES;
        }

        if (!quip_hal_ensure_on_audio_queue(micUid)) {
            os_unfair_lock_lock(&g_audio_lock);
            if (g_capture_token == token) atomic_store_explicit(&g_capturing, false, memory_order_release);
            os_unfair_lock_unlock(&g_audio_lock);
            quip_end_capture_activity();
            quip_bridge_set_tray_state(0);
            quip_push_event(QUIP_EV_PTT_CANCEL, @"Microfone indisponivel");
            return;
        }

        double halSrNow = atomic_load_explicit(&g_hal_sample_rate, memory_order_relaxed);
        os_unfair_lock_lock(&g_pcm_lock);
        if (g_pcm_token == token) g_pcm_sample_rate = halSrNow;
        os_unfair_lock_unlock(&g_pcm_lock);

        atomic_store_explicit(&g_hal_active_token, token, memory_order_release);
        OSStatus st = AudioDeviceStart(g_hal_dev, g_hal_proc_id);
        if (st == noErr) {
            os_unfair_lock_lock(&g_audio_lock);
            BOOL okNow = atomic_load_explicit(&g_capturing, memory_order_relaxed) && (g_capture_token == token);
            if (!okNow) atomic_store_explicit(&g_hal_active_token, 0, memory_order_release);
            os_unfair_lock_unlock(&g_audio_lock);
            if (okNow) {
                quip_log("audio_start ok (HAL %.0fHz ch=%u) in %.1f ms",
                         halSrNow, (unsigned)g_hal_channels, (quip_monotonic_sec() - pttStart) * 1000.0);
            } else {
                AudioDeviceStop(g_hal_dev, g_hal_proc_id);
            }
        } else {
            quip_log("AudioDeviceStart failed: %d (resetting HAL proc)", (int)st);
            quip_hal_dispose_on_audio_queue();
            os_unfair_lock_lock(&g_audio_lock);
            if (g_capture_token == token) atomic_store_explicit(&g_capturing, false, memory_order_release);
            os_unfair_lock_unlock(&g_audio_lock);
            quip_end_capture_activity();
            quip_bridge_set_tray_state(0);
            quip_push_event(QUIP_EV_PTT_CANCEL, @"Erro ao abrir microfone");
        }
    });

    // Open / wake TinyASR session asynchronously on high-QoS queue (~2 ms wake from frozen arena).
    dispatch_async(g_asr_queue, ^{
        @autoreleasepool {
            os_unfair_lock_lock(&g_audio_lock);
            uint64_t curTok = g_capture_token;
            os_unfair_lock_unlock(&g_audio_lock);
            if (token != curTok) return;
            quip_cancel_hibernate_timer_locked();
            BOOL needLid = [[langMode uppercaseString] isEqualToString:@"AUTO"];
            if (!quip_ensure_models_loaded_on_asr_queue(packId, needLid)) {
                return;
            }
            quip_close_session_on_asr_queue();
            g_total_samples = 0;
            g_inference_sec = 0.0;
            g_session_active = YES;

            if (needLid && g_lid_model) {
                g_awaiting_lid = YES;
                g_session_lang = @"pt";
            } else {
                g_awaiting_lid = NO;
                NSString *target = needLid ? @"pt" : [langMode lowercaseString];
                g_session_lang = target;
                char err[256];
                memset(err, 0, sizeof(err));
                // low_cpu=1: greedy mid-sentence streaming + 10s EOU window, full beam=4 on final commits!
                g_session = tinyasr_session_new(g_asr_models, target.UTF8String, quip_monotonic_sec, 4, 1, err, sizeof(err));
                if (g_session) {
                    quip_apply_bias_to_session();
                }
            }
        }
    });

    // Run latency-activity assertion, post-paste watcher flush, and bounded AX focus snapshot off the main thread.
    uint64_t focusSeq = atomic_fetch_add_explicit(&g_focus_req_seq, 1, memory_order_acq_rel) + 1;
    if (g_aux_queue) {
        dispatch_async(g_aux_queue, ^{
            quip_begin_capture_activity();
            quip_stop_correction_watch_internal(g_watch_had_relevant_edit);
            NSRunningApplication *front = [NSWorkspace sharedWorkspace].frontmostApplication;
            NSString *appName = [front.localizedName copy] ?: @"";
            NSString *bundleId = [front.bundleIdentifier copy] ?: @"";
            quip_snapshot_focused_field_bg(appName, bundleId, focusSeq);
        });
    } else {
        quip_begin_capture_activity();
        NSRunningApplication *front = [NSWorkspace sharedWorkspace].frontmostApplication;
        NSString *appName = [front.localizedName copy] ?: @"";
        NSString *bundleId = [front.bundleIdentifier copy] ?: @"";
        quip_snapshot_focused_field_bg(appName, bundleId, focusSeq);
    }

    // Defer sound cue & tray icon swap by 15ms so Blood's BridgeWake + OverlayHud reveal always runs FIRST (<5ms)!
    dispatch_after(dispatch_time(DISPATCH_TIME_NOW, 15 * NSEC_PER_MSEC), dispatch_get_main_queue(), ^{
        os_unfair_lock_lock(&g_audio_lock);
        BOOL stillLive = atomic_load_explicit(&g_capturing, memory_order_relaxed) && (g_capture_token == token);
        os_unfair_lock_unlock(&g_audio_lock);
        if (!stillLive) return;
        quip_bridge_set_tray_state(1);
        if (soundCues) {
            if (g_snd_start) {
                [g_snd_start stop];
                g_snd_start.volume = 0.25f;
                [g_snd_start play];
            } else {
                quip_bridge_play_cue(0);
            }
        }
    });
}

static void quip_stop_audio_capture_internal(void) {
    os_unfair_lock_lock(&g_audio_lock);
    BOOL was = atomic_exchange_explicit(&g_capturing, false, memory_order_acq_rel);
    atomic_store_explicit(&g_hal_active_token, 0, memory_order_release);
    os_unfair_lock_unlock(&g_audio_lock);
    if (!was) return;

    if (g_audio_queue) {
        dispatch_async(g_audio_queue, ^{
            if (g_hal_dev != kAudioObjectUnknown && g_hal_proc_id) {
                // Stop immediately (~1.1 ms) so orange mic dot clears right away while keeping IOProc registered.
                AudioDeviceStop(g_hal_dev, g_hal_proc_id);
            }
        });
    }
    os_unfair_lock_lock(&g_wave_lock);
    memset(g_wave_bars, 0, sizeof(g_wave_bars));
    os_unfair_lock_unlock(&g_wave_lock);
}

static void quip_finish_capture_internal(void) {
    double upSec = quip_monotonic_sec();
    os_unfair_lock_lock(&g_audio_lock);
    double held = upSec - g_ptt_down_sec;
    uint64_t token = g_capture_token;
    os_unfair_lock_unlock(&g_audio_lock);
    quip_stop_audio_capture_internal();

    if (held < 0.20) {
        // Brief tap: cancel silently.
        dispatch_async(g_asr_queue, ^{
            if (token != g_capture_token) return;
            quip_close_session_on_asr_queue();
            quip_schedule_hibernate_on_asr_queue();
        });
        quip_end_capture_activity();
        quip_bridge_set_tray_state(0);
        quip_push_event(QUIP_EV_PTT_CANCEL, @"short");
        return;
    }

    quip_bridge_set_tray_state(2);
    quip_push_event(QUIP_EV_PTT_UP, @"");

    // Dispatch directly to g_asr_queue without stalling behind CoreAudio Stop IPC (~1-15 ms saved).
    dispatch_async(g_asr_queue, ^{
        @autoreleasepool {
            os_unfair_lock_lock(&g_audio_lock);
            uint64_t curTok = g_capture_token;
            os_unfair_lock_unlock(&g_audio_lock);
            if (token != curTok) return;
            // Drain any remaining buffered native PCM samples through the resampler before finish!
            quip_drain_pcm_ring_on_asr_queue(token);
            double finishStart = quip_monotonic_sec();
            if (g_awaiting_lid && g_lid_buf_len > 0) {
                quip_promote_lid_on_asr_queue();
            }
            if (g_session) {
                // Re-apply context only if focus/bias strings changed since session open (saves ~3.43 ms).
                quip_apply_bias_to_session();
                double t0 = quip_monotonic_sec();
                const char *ev = tinyasr_session_finish(g_session);
                g_inference_sec += (quip_monotonic_sec() - t0);
                quip_apply_tinyasr_events(ev, YES);
            }
            NSString *finalText = quip_build_final_text();
            NSString *lang = [g_session_lang uppercaseString] ?: @"PT";
            double durSec = (double)g_total_samples / 16000.0;
            if (durSec < 0.1) durSec = 0.1;
            double procMs = g_inference_sec * 1000.0;
            double finishWallMs = (quip_monotonic_sec() - finishStart) * 1000.0;
            if (procMs < finishWallMs) procMs = finishWallMs;
            if (procMs < 1.0) procMs = 1.0;

            os_unfair_lock_lock(&g_focus_lock);
            NSString *prefixTail = g_focus_prefix.length > 200
                ? [g_focus_prefix substringFromIndex:g_focus_prefix.length - 200]
                : (g_focus_prefix ?: @"");
            NSString *suffixHead = g_focus_suffix.length > 60
                ? [g_focus_suffix substringToIndex:60]
                : (g_focus_suffix ?: @"");
            NSString *appLabel = g_focus_app_name ?: @"";
            NSString *appBundle = g_focus_bundle_id ?: @"";
            os_unfair_lock_unlock(&g_focus_lock);

            // Emit compact UTF-8 JSON (zero NSString appendFormat allocs, drops unused rtf_x1000)
            // BEFORE freeing session & trimming memory so Cmd+V delivery fires immediately!
            char jsonBuf[16384];
            size_t jn = 0;
            char numBuf[96];
            int nl = snprintf(numBuf, sizeof(numBuf), "\",\"dur_ms\":%lld,\"proc_ms\":%lld,\"prefix\":\"",
                              (long long)llround(durSec * 1000.0), (long long)llround(procMs));
            quip_buf_append_cstr(jsonBuf, sizeof(jsonBuf), &jn, "{\"text\":\"");
            quip_buf_append_json_str(jsonBuf, sizeof(jsonBuf), &jn, finalText.UTF8String);
            quip_buf_append_cstr(jsonBuf, sizeof(jsonBuf), &jn, "\",\"lang\":\"");
            quip_buf_append_json_str(jsonBuf, sizeof(jsonBuf), &jn, lang.UTF8String);
            if (nl > 0) quip_buf_append(jsonBuf, sizeof(jsonBuf), &jn, numBuf, (size_t)nl);
            quip_buf_append_json_str(jsonBuf, sizeof(jsonBuf), &jn, prefixTail.UTF8String);
            quip_buf_append_cstr(jsonBuf, sizeof(jsonBuf), &jn, "\",\"suffix\":\"");
            quip_buf_append_json_str(jsonBuf, sizeof(jsonBuf), &jn, suffixHead.UTF8String);
            quip_buf_append_cstr(jsonBuf, sizeof(jsonBuf), &jn, "\",\"app\":\"");
            quip_buf_append_json_str(jsonBuf, sizeof(jsonBuf), &jn, appLabel.UTF8String);
            quip_buf_append_cstr(jsonBuf, sizeof(jsonBuf), &jn, "\",\"bundle\":\"");
            quip_buf_append_json_str(jsonBuf, sizeof(jsonBuf), &jn, appBundle.UTF8String);
            quip_buf_append_cstr(jsonBuf, sizeof(jsonBuf), &jn, "\"}");

            quip_push_event_bytes(QUIP_EV_FINAL_READY, jsonBuf, jn);
            quip_log("final_ready in %.1f ms post-UP (dur=%.2fs proc=%.0fms bytes=%zu)",
                     (quip_monotonic_sec() - upSec) * 1000.0, durSec, procMs, jn);

            os_unfair_lock_lock(&g_wave_lock);
            g_live_preview = @"";
            os_unfair_lock_unlock(&g_wave_lock);

            quip_bridge_set_tray_state(0);
            quip_close_session_on_asr_queue();
            quip_schedule_hibernate_on_asr_queue();
            quip_end_capture_activity();
        }
    });
}

static void quip_cancel_capture_internal(void) {
    os_unfair_lock_lock(&g_audio_lock);
    ++g_capture_token;
    os_unfair_lock_unlock(&g_audio_lock);
    quip_stop_audio_capture_internal();
    quip_end_capture_activity();
    dispatch_async(g_asr_queue, ^{
        quip_close_session_on_asr_queue();
        quip_schedule_hibernate_on_asr_queue();
    });
    os_unfair_lock_lock(&g_wave_lock);
    g_live_preview = @"";
    os_unfair_lock_unlock(&g_wave_lock);
    os_unfair_lock_lock(&g_cfg_lock);
    int32_t soundCues = g_sound_cues;
    os_unfair_lock_unlock(&g_cfg_lock);
    if (soundCues) quip_bridge_play_cue(2);
    quip_bridge_set_tray_state(0);
    quip_push_event(QUIP_EV_PTT_CANCEL, @"user");
}

// ---------------------------------------------------------------------------
// Global Left Option (kVK_Option = 58) hotkey tap
// ---------------------------------------------------------------------------

static void quip_set_key_tap_enabled(BOOL enabled) {
    if (g_key_event_tap) {
        CGEventTapEnable(g_key_event_tap, enabled ? true : false);
    }
}

static void quip_handle_flags_change(int64_t keycode, CGEventFlags flags) {
    if (keycode != kVK_Option) return;
    BOOL altDown = (flags & kCGEventFlagMaskAlternate) != 0;
    BOOL otherMods = (flags & (kCGEventFlagMaskCommand | kCGEventFlagMaskControl | kCGEventFlagMaskShift)) != 0;

    if (altDown && !g_left_opt_down) {
        if (otherMods) {
            g_opt_combo_aborted = YES;
            return;
        }
        g_left_opt_down = YES;
        g_opt_combo_aborted = NO;
        quip_set_key_tap_enabled(YES);
        quip_log("left_option DOWN");
        // Fire immediately (0 ms main-queue hop) so the HUD appears on the exact keypress frame!
        quip_start_audio_capture_internal();
    } else if (!altDown && g_left_opt_down) {
        g_left_opt_down = NO;
        quip_set_key_tap_enabled(NO);
        if (g_opt_combo_aborted) {
            g_opt_combo_aborted = NO;
            return;
        }
        quip_log("left_option UP");
        quip_finish_capture_internal();
    }
}

static CGEventRef quip_event_tap_cb(CGEventTapProxy proxy, CGEventType type, CGEventRef event, void *refcon) {
    (void)proxy;
    if (type == kCGEventTapDisabledByTimeout || type == kCGEventTapDisabledByUserInput) {
        if (refcon == (void *)1) {
            if (g_key_event_tap && g_left_opt_down) CGEventTapEnable(g_key_event_tap, true);
        } else {
            if (g_event_tap) CGEventTapEnable(g_event_tap, true);
        }
        return event;
    }
    if (type == kCGEventFlagsChanged) {
        int64_t keycode = CGEventGetIntegerValueField(event, kCGKeyboardEventKeycode);
        CGEventFlags flags = CGEventGetFlags(event);
        quip_handle_flags_change(keycode, flags);
    } else if (type == kCGEventKeyDown && g_left_opt_down) {
        int64_t keycode = CGEventGetIntegerValueField(event, kCGKeyboardEventKeycode);
        if (keycode == kVK_Escape) {
            g_opt_combo_aborted = YES;
            quip_set_key_tap_enabled(NO);
            dispatch_async(dispatch_get_main_queue(), ^{
                quip_cancel_capture_internal();
            });
        } else if ((quip_monotonic_sec() - g_ptt_down_sec) < 0.35) {
            // User used Option+<key> macOS shortcut; abort PTT cleanly.
            g_opt_combo_aborted = YES;
            quip_set_key_tap_enabled(NO);
            dispatch_async(dispatch_get_main_queue(), ^{
                quip_cancel_capture_internal();
            });
        }
    }
    return event;
}

static void quip_install_hotkey_tap(void) {
    if (g_event_tap) return;
    // Listen ONLY to modifier changes in standby so normal typing system-wide sends zero IPC wakeups to Quip!
    g_event_tap = CGEventTapCreate(kCGSessionEventTap,
                                   kCGHeadInsertEventTap,
                                   kCGEventTapOptionListenOnly,
                                   CGEventMaskBit(kCGEventFlagsChanged),
                                   quip_event_tap_cb,
                                   NULL);
    if (g_event_tap) {
        if (g_global_flags_monitor) {
            [NSEvent removeMonitor:g_global_flags_monitor];
            g_global_flags_monitor = nil;
        }
        if (g_local_flags_monitor) {
            [NSEvent removeMonitor:g_local_flags_monitor];
            g_local_flags_monitor = nil;
        }
        g_event_tap_src = CFMachPortCreateRunLoopSource(kCFAllocatorDefault, g_event_tap, 0);
        CFRunLoopAddSource(CFRunLoopGetMain(), g_event_tap_src, kCFRunLoopCommonModes);
        CGEventTapEnable(g_event_tap, true);

        // Secondary KeyDown tap stays disabled in WindowServer except while Left Option is held.
        if (!g_key_event_tap) {
            g_key_event_tap = CGEventTapCreate(kCGSessionEventTap,
                                               kCGHeadInsertEventTap,
                                               kCGEventTapOptionListenOnly,
                                               CGEventMaskBit(kCGEventKeyDown),
                                               quip_event_tap_cb,
                                               (void *)1);
            if (g_key_event_tap) {
                g_key_event_tap_src = CFMachPortCreateRunLoopSource(kCFAllocatorDefault, g_key_event_tap, 0);
                CFRunLoopAddSource(CFRunLoopGetMain(), g_key_event_tap_src, kCFRunLoopCommonModes);
                CGEventTapEnable(g_key_event_tap, g_left_opt_down ? true : false);
            }
        }
        quip_log("hotkey: CGEventTap active (mic=%d ax=%d input=%d)",
                 [AVCaptureDevice authorizationStatusForMediaType:AVMediaTypeAudio] == AVAuthorizationStatusAuthorized,
                 AXIsProcessTrusted() ? 1 : 0,
                 CGPreflightListenEventAccess() ? 1 : 0);
    } else {
        quip_log("hotkey: CGEventTapCreate NULL (mic=%d ax=%d input=%d) -> using NSEvent fallback",
                 [AVCaptureDevice authorizationStatusForMediaType:AVMediaTypeAudio] == AVAuthorizationStatusAuthorized,
                 AXIsProcessTrusted() ? 1 : 0,
                 CGPreflightListenEventAccess() ? 1 : 0);
        if (!g_global_flags_monitor) {
            g_global_flags_monitor = [NSEvent addGlobalMonitorForEventsMatchingMask:NSEventMaskFlagsChanged
                                                                            handler:^(NSEvent *ev) {
                quip_handle_flags_change((int64_t)ev.keyCode, (CGEventFlags)ev.modifierFlags);
            }];
        }
        if (!g_local_flags_monitor) {
            g_local_flags_monitor = [NSEvent addLocalMonitorForEventsMatchingMask:NSEventMaskFlagsChanged
                                                                          handler:^NSEvent *(NSEvent *ev) {
                quip_handle_flags_change((int64_t)ev.keyCode, (CGEventFlags)ev.modifierFlags);
                return ev;
            }];
        }
    }
}

// Patch Blood's UiAppDelegate so System Settings "Quit & Reopen" and Cmd+Q truly terminate
// instead of returning NSTerminateCancel (red X close still hides to menu bar!).
static NSApplicationTerminateReply quip_swizzled_should_terminate(id self, SEL _cmd, NSApplication *sender) {
    (void)self; (void)_cmd; (void)sender;
    quip_log("applicationShouldTerminate -> NSTerminateNow");
    if (g_event_tap) {
        CGEventTapEnable(g_event_tap, false);
    }
    if (g_key_event_tap) {
        CGEventTapEnable(g_key_event_tap, false);
    }
    if (g_status_item) {
        [[NSStatusBar systemStatusBar] removeStatusItem:g_status_item];
        g_status_item = nil;
    }
    return NSTerminateNow;
}

static void quip_swizzled_cmd_quit(id self, SEL _cmd, id sender) {
    (void)self; (void)_cmd; (void)sender;
    quip_log("cmdQuit -> [NSApp terminate:nil]");
    [NSApp terminate:nil];
}

static BOOL quip_swizzled_should_reopen(id self, SEL _cmd, NSApplication *sender, BOOL flag) {
    (void)self; (void)_cmd; (void)sender; (void)flag;
    quip_restore_dock_and_show_main_on_main("app_reopen");
    return YES;
}

static void quip_patch_app_termination(void) {
    static BOOL patched = NO;
    if (patched) return;
    Class cls = NSClassFromString(@"UiAppDelegate");
    if (!cls) {
        id del = [NSApp delegate];
        if (del) cls = [del class];
    }
    if (!cls) return;
    Method mTerm = class_getInstanceMethod(cls, @selector(applicationShouldTerminate:));
    Method mQuit = class_getInstanceMethod(cls, @selector(cmdQuit:));
    Method mReopen = class_getInstanceMethod(cls, @selector(applicationShouldHandleReopen:hasVisibleWindows:));
    if (mTerm) {
        method_setImplementation(mTerm, (IMP)quip_swizzled_should_terminate);
    }
    if (mQuit) {
        method_setImplementation(mQuit, (IMP)quip_swizzled_cmd_quit);
    }
    if (mReopen) {
        method_setImplementation(mReopen, (IMP)quip_swizzled_should_reopen);
    }
    patched = YES;
    quip_log("patched UiAppDelegate (term=%d quit=%d reopen=%d)",
             mTerm != NULL ? 1 : 0, mQuit != NULL ? 1 : 0, mReopen != NULL ? 1 : 0);
}

static void quip_setup_menu_bar(void) {
    if (g_status_item) return;
    dispatch_async(dispatch_get_main_queue(), ^{
        quip_patch_app_termination();
        // Decode only the 256px (128pt @2x) sub-image directly via ImageIO with caching disabled,
        // avoiding the 16.8 MB 2048x2048 master PNG decode and 1 MB CGImageSource retention.
        NSString *iconPath = [[NSBundle mainBundle] pathForResource:@"AppIcon" ofType:@"icns"];
        if (iconPath.length > 0) {
            NSURL *iconUrl = [NSURL fileURLWithPath:iconPath];
            NSDictionary *srcOpts = @{ (__bridge id)kCGImageSourceShouldCache: @NO };
            CGImageSourceRef src = CGImageSourceCreateWithURL((__bridge CFURLRef)iconUrl, (__bridge CFDictionaryRef)srcOpts);
            if (src) {
                NSDictionary *thumbOpts = @{
                    (__bridge id)kCGImageSourceShouldCache: @NO,
                    (__bridge id)kCGImageSourceCreateThumbnailFromImageAlways: @YES,
                    (__bridge id)kCGImageSourceThumbnailMaxPixelSize: @256
                };
                CGImageRef cgImg = CGImageSourceCreateThumbnailAtIndex(src, 0, (__bridge CFDictionaryRef)thumbOpts);
                CFRelease(src);
                if (cgImg) {
                    NSImage *dockIcon = [[NSImage alloc] initWithCGImage:cgImg size:NSMakeSize(128, 128)];
                    CFRelease(cgImg);
                    g_dock_icon_img = dockIcon;
                    if (g_want_dock_visible) {
                        [NSApp setApplicationIconImage:dockIcon];
                    }
                    quip_log("app_icon loaded (256px direct thumb) from %s", iconPath.UTF8String);
                }
            }
        }
        if (g_status_item) return;
        // Pre-cache tray SF Symbols so PTT_DOWN has zero cold-load stall!
        g_tray_img_idle = [NSImage imageWithSystemSymbolName:@"waveform" accessibilityDescription:@"Quip"];
        [g_tray_img_idle setTemplate:YES];
        g_tray_img_rec = [NSImage imageWithSystemSymbolName:@"waveform.circle.fill" accessibilityDescription:@"Quip"];
        [g_tray_img_rec setTemplate:YES];
        g_tray_img_busy = [NSImage imageWithSystemSymbolName:@"ellipsis.circle" accessibilityDescription:@"Quip"];
        [g_tray_img_busy setTemplate:YES];

        g_snd_start = [[NSSound soundNamed:@"Tink"] copy];
        // Defer silent NSSound output prime until after boot TinyASR prewarm finishes so CoreAudio HAL never contends with model loading.
        dispatch_after(dispatch_time(DISPATCH_TIME_NOW, 550 * NSEC_PER_MSEC), dispatch_get_main_queue(), ^{
            os_unfair_lock_lock(&g_cfg_lock);
            int32_t cues = g_sound_cues;
            os_unfair_lock_unlock(&g_cfg_lock);
            os_unfair_lock_lock(&g_audio_lock);
            BOOL busy = g_capturing;
            os_unfair_lock_unlock(&g_audio_lock);
            if (cues && !busy && g_snd_start) {
                g_snd_start.volume = 0.0f;
                [g_snd_start play];
                dispatch_after(dispatch_time(DISPATCH_TIME_NOW, 100 * NSEC_PER_MSEC), dispatch_get_main_queue(), ^{
                    os_unfair_lock_lock(&g_audio_lock);
                    BOOL nowBusy = g_capturing;
                    os_unfair_lock_unlock(&g_audio_lock);
                    if (!nowBusy) {
                        [g_snd_start stop];
                        g_snd_start.volume = 0.25f;
                    }
                });
            }
        });

        g_tray_target = [[QuipTrayTarget alloc] init];
        [[NSNotificationCenter defaultCenter]
            addObserver:g_tray_target
               selector:@selector(onAppDidBecomeActive:)
                   name:NSApplicationDidBecomeActiveNotification
                 object:NSApp];

        if (!g_want_dock_visible) {
            quip_apply_dock_visibility_on_main(NO);
        }
        g_status_item = [[NSStatusBar systemStatusBar] statusItemWithLength:NSVariableStatusItemLength];
        if (g_status_item.button) {
            if (g_tray_img_idle) {
                g_status_item.button.image = g_tray_img_idle;
            } else {
                g_status_item.button.title = @"Quip";
            }
            g_status_item.button.toolTip = @"Quip (Option esquerdo para ditar)";
        }
        NSMenu *menu = [[NSMenu alloc] initWithTitle:@"Quip"];
        NSMenuItem *openItem = [[NSMenuItem alloc] initWithTitle:@"Abrir Quip" action:@selector(openMainWindow:) keyEquivalent:@""];
        openItem.target = g_tray_target;
        [menu addItem:openItem];
        [menu addItem:[NSMenuItem separatorItem]];
        NSMenuItem *quitItem = [[NSMenuItem alloc] initWithTitle:@"Sair do Quip" action:@selector(quitApp:) keyEquivalent:@"q"];
        quitItem.target = g_tray_target;
        [menu addItem:quitItem];
        g_status_item.menu = menu;
    });
}

// ---------------------------------------------------------------------------
// Public C ABI
// ---------------------------------------------------------------------------

int32_t quip_bridge_init(const uint8_t *models_dir, size_t models_dir_len,
                         const uint8_t *assets_dir, size_t assets_dir_len) {
    if (g_initialized) return 1;
    g_initialized = YES;
    g_models_dir = quip_nsstring(models_dir, models_dir_len);
    g_assets_dir = quip_nsstring(assets_dir, assets_dir_len);
    if (![[NSFileManager defaultManager] fileExistsAtPath:[g_assets_dir stringByAppendingPathComponent:@"en-es-it-pt.tzf.gz"]]) {
        NSString *bundleModels = [[[NSBundle mainBundle] resourcePath] stringByAppendingPathComponent:@"models"];
        if (bundleModels.length > 0 && [[NSFileManager defaultManager] fileExistsAtPath:bundleModels]) {
            g_assets_dir = bundleModels;
        }
    }
    g_committed_text = [NSMutableString stringWithCapacity:256];
    g_partial_text = [NSMutableString stringWithCapacity:128];
    g_focus_sem = dispatch_semaphore_create(0);

    if (pipe(g_wake_pipe) == 0) {
        int f0 = fcntl(g_wake_pipe[0], F_GETFL, 0);
        fcntl(g_wake_pipe[0], F_SETFL, f0 | O_NONBLOCK);
        int f1 = fcntl(g_wake_pipe[1], F_GETFL, 0);
        fcntl(g_wake_pipe[1], F_SETFL, f1 | O_NONBLOCK);
    }

    dispatch_queue_attr_t attr = dispatch_queue_attr_make_with_qos_class(DISPATCH_QUEUE_SERIAL, QOS_CLASS_USER_INTERACTIVE, 0);
    g_asr_queue = dispatch_queue_create("io.quip.tinyasr", attr);
    g_audio_queue = dispatch_queue_create("io.quip.audio", attr);
    dispatch_queue_attr_t auxAttr = dispatch_queue_attr_make_with_qos_class(DISPATCH_QUEUE_SERIAL, QOS_CLASS_USER_INITIATED, 0);
    g_aux_queue = dispatch_queue_create("io.quip.aux", auxAttr);

    // Disable App Nap timer/event coalescing while still allowing Mac idle/display sleep (0% idle CPU).
    os_unfair_lock_lock(&g_act_lock);
    if (!g_standby_activity) {
        g_standby_activity = [[NSProcessInfo processInfo]
            beginActivityWithOptions:NSActivityUserInitiatedAllowingIdleSystemSleep
                              reason:@"Quip low-latency Left Option hotkey wakeup"];
    }
    os_unfair_lock_unlock(&g_act_lock);

    // Unpack bundled .gz models once on boot (prewarm_asr in init_app_state loads the configured pack).
    dispatch_async(g_asr_queue, ^{
        quip_unpack_bundled_models_sync(NO);
        BOOL hv = (access([g_models_dir stringByAppendingPathComponent:@"silero_vad.onnx"].fileSystemRepresentation, R_OK) == 0);
        BOOL hp = (access([g_models_dir stringByAppendingPathComponent:@"tinypar.tpar"].fileSystemRepresentation, R_OK) == 0);
        BOOL hl = (access([g_models_dir stringByAppendingPathComponent:@"tinylid.bin"].fileSystemRepresentation, R_OK) == 0);
        os_unfair_lock_lock(&g_status_lock);
        g_has_vad = hv;
        g_has_para = hp;
        g_has_lid = hl;
        os_unfair_lock_unlock(&g_status_lock);
    });

    dispatch_async(dispatch_get_main_queue(), ^{
        quip_install_hotkey_tap();
        quip_setup_menu_bar();
    });

    return 1;
}

void quip_bridge_shutdown(void) {
    if (!g_initialized) return;
    g_initialized = NO;
    quip_stop_audio_capture_internal();

    if (g_key_event_tap) {
        CGEventTapEnable(g_key_event_tap, false);
        if (g_key_event_tap_src) {
            CFRunLoopRemoveSource(CFRunLoopGetMain(), g_key_event_tap_src, kCFRunLoopCommonModes);
            CFRelease(g_key_event_tap_src);
            g_key_event_tap_src = NULL;
        }
        CFRelease(g_key_event_tap);
        g_key_event_tap = NULL;
    }
    if (g_event_tap) {
        CGEventTapEnable(g_event_tap, false);
        if (g_event_tap_src) {
            CFRunLoopRemoveSource(CFRunLoopGetMain(), g_event_tap_src, kCFRunLoopCommonModes);
            CFRelease(g_event_tap_src);
            g_event_tap_src = NULL;
        }
        CFRelease(g_event_tap);
        g_event_tap = NULL;
    }
    if (g_global_flags_monitor) {
        [NSEvent removeMonitor:g_global_flags_monitor];
        g_global_flags_monitor = nil;
    }
    if (g_local_flags_monitor) {
        [NSEvent removeMonitor:g_local_flags_monitor];
        g_local_flags_monitor = nil;
    }
    if (g_status_item) {
        [[NSStatusBar systemStatusBar] removeStatusItem:g_status_item];
        g_status_item = nil;
    }
    if (g_aux_queue) {
        dispatch_sync(g_aux_queue, ^{
            quip_stop_correction_watch_internal(NO);
        });
    } else {
        quip_stop_correction_watch_internal(NO);
    }
    if (g_audio_queue) {
        dispatch_sync(g_audio_queue, ^{
            quip_hal_dispose_on_audio_queue();
            if (g_hal_default_listener_installed) {
                AudioObjectPropertyAddress defProp = {
                    kAudioHardwarePropertyDefaultInputDevice,
                    kAudioObjectPropertyScopeGlobal,
                    kAudioObjectPropertyElementMain
                };
                AudioObjectRemovePropertyListener(kAudioObjectSystemObject, &defProp, quip_default_input_changed_cb, NULL);
                g_hal_default_listener_installed = NO;
            }
        });
    }
    if (g_paste_ev_src) {
        CFRelease(g_paste_ev_src);
        g_paste_ev_src = NULL;
    }
    if (g_asr_queue) {
        dispatch_sync(g_asr_queue, ^{
            quip_destroy_models_on_asr_queue();
        });
    }
    quip_end_capture_activity();
    os_unfair_lock_lock(&g_act_lock);
    id<NSObject> sAct = g_standby_activity;
    g_standby_activity = nil;
    os_unfair_lock_unlock(&g_act_lock);
    if (sAct) {
        [[NSProcessInfo processInfo] endActivity:sAct];
    }
    if (g_wake_pipe[0] >= 0) { close(g_wake_pipe[0]); g_wake_pipe[0] = -1; }
    if (g_wake_pipe[1] >= 0) { close(g_wake_pipe[1]); g_wake_pipe[1] = -1; }
}

int32_t quip_bridge_wake_fd(void) {
    return g_wake_pipe[0];
}

uint64_t quip_bridge_poll_event(uint8_t *payload_buf, size_t payload_cap) {
    // Drain pipe bytes first, then re-signal if ring still holds items after popping one.
    if (g_wake_pipe[0] >= 0) {
        uint8_t tmp[64];
        while (read(g_wake_pipe[0], tmp, sizeof(tmp)) > 0) {}
    }

    uint32_t kind = QUIP_EV_NONE;
    NSData *payload = nil;
    BOOL morePending = NO;

    os_unfair_lock_lock(&g_event_lock);
    if (g_event_head != g_event_tail) {
        kind = g_event_ring[g_event_head].kind;
        payload = g_event_ring[g_event_head].payload;
        g_event_ring[g_event_head].payload = nil;
        g_event_head = (g_event_head + 1u) % QUIP_EVENT_RING_CAP;
        morePending = (g_event_head != g_event_tail);
    }
    os_unfair_lock_unlock(&g_event_lock);
    if (morePending) {
        quip_signal_wake();
    }

    uint32_t copied = 0;
    if (payload && payload.length > 0 && payload_buf && payload_cap > 0) {
        size_t n = payload.length < payload_cap ? payload.length : payload_cap;
        memcpy(payload_buf, payload.bytes, n);
        copied = (uint32_t)n;
    }
    if (kind == QUIP_EV_PTT_DOWN) {
        os_unfair_lock_lock(&g_audio_lock);
        double pttStart = g_ptt_down_sec;
        os_unfair_lock_unlock(&g_audio_lock);
        quip_log("ui_polled PTT_DOWN in %.1f ms", (quip_monotonic_sec() - pttStart) * 1000.0);
    }
    return ((uint64_t)kind << 32) | (uint64_t)copied;
}

uint32_t quip_bridge_permissions(void) {
    uint32_t mask = 0;
    if ([AVCaptureDevice authorizationStatusForMediaType:AVMediaTypeAudio] == AVAuthorizationStatusAuthorized) {
        mask |= 1u;
        g_mic_authorized_cached = YES;
    } else {
        g_mic_authorized_cached = NO;
    }
    if (AXIsProcessTrusted()) {
        mask |= 2u;
    }
    if (CGPreflightListenEventAccess()) {
        mask |= 4u;
    }
    // Retry installing event tap automatically once user grants permission!
    if ((mask & 6u) != 0 && !g_event_tap) {
        dispatch_async(dispatch_get_main_queue(), ^{
            quip_install_hotkey_tap();
        });
    }
    return mask;
}

void quip_bridge_request_mic_permission(void) {
    [AVCaptureDevice requestAccessForMediaType:AVMediaTypeAudio completionHandler:^(BOOL granted) {
        (void)granted;
        quip_signal_wake();
    }];
}

void quip_bridge_open_privacy_pane(int32_t kind) {
    NSString *urlStr = @"x-apple.systempreferences:com.apple.preference.security?Privacy_Microphone";
    if (kind == 1) {
        NSDictionary *opts = @{(__bridge id)kAXTrustedCheckOptionPrompt: @YES};
        AXIsProcessTrustedWithOptions((__bridge CFDictionaryRef)opts);
        urlStr = @"x-apple.systempreferences:com.apple.preference.security?Privacy_Accessibility";
    } else if (kind == 2) {
        CGRequestListenEventAccess();
        urlStr = @"x-apple.systempreferences:com.apple.preference.security?Privacy_ListenEvent";
    }
    NSURL *url = [NSURL URLWithString:urlStr];
    if (url) {
        [[NSWorkspace sharedWorkspace] openURL:url];
    }
}

int32_t quip_bridge_list_mics(uint8_t *buf, size_t cap) {
    AudioDeviceID defaultId = kAudioObjectUnknown;
    UInt32 defSize = sizeof(defaultId);
    AudioObjectPropertyAddress defProp = {
        kAudioHardwarePropertyDefaultInputDevice,
        kAudioObjectPropertyScopeGlobal,
        kAudioObjectPropertyElementMain
    };
    AudioObjectGetPropertyData(kAudioObjectSystemObject, &defProp, 0, NULL, &defSize, &defaultId);

    AudioObjectPropertyAddress prop = {
        kAudioHardwarePropertyDevices,
        kAudioObjectPropertyScopeGlobal,
        kAudioObjectPropertyElementMain
    };
    UInt32 size = 0;
    if (AudioObjectGetPropertyDataSize(kAudioObjectSystemObject, &prop, 0, NULL, &size) != noErr || size == 0) {
        return quip_copy_nsstring(@"[]", buf, cap);
    }
    UInt32 count = size / sizeof(AudioDeviceID);
    AudioDeviceID *devs = (AudioDeviceID *)malloc(size);
    if (!devs) return quip_copy_nsstring(@"[]", buf, cap);

    char jsonBuf[8192];
    size_t jn = 0;
    quip_buf_append_cstr(jsonBuf, sizeof(jsonBuf), &jn, "[");
    BOOL first = YES;
    if (AudioObjectGetPropertyData(kAudioObjectSystemObject, &prop, 0, NULL, &size, devs) == noErr) {
        for (UInt32 i = 0; i < count; i++) {
            // Check if device has input channels.
            AudioObjectPropertyAddress streamProp = {
                kAudioDevicePropertyStreamConfiguration,
                kAudioDevicePropertyScopeInput,
                kAudioObjectPropertyElementMain
            };
            UInt32 scSize = 0;
            if (AudioObjectGetPropertyDataSize(devs[i], &streamProp, 0, NULL, &scSize) != noErr || scSize == 0) continue;
            AudioBufferList *abl = (AudioBufferList *)malloc(scSize);
            UInt32 inputChannels = 0;
            if (abl) {
                if (AudioObjectGetPropertyData(devs[i], &streamProp, 0, NULL, &scSize, abl) == noErr) {
                    for (UInt32 b = 0; b < abl->mNumberBuffers; b++) {
                        inputChannels += abl->mBuffers[b].mNumberChannels;
                    }
                }
                free(abl);
            }
            if (inputChannels == 0) continue;

            CFStringRef uidRef = NULL;
            CFStringRef nameRef = NULL;
            UInt32 s1 = sizeof(uidRef), s2 = sizeof(nameRef);
            AudioObjectPropertyAddress uidProp = { kAudioDevicePropertyDeviceUID, kAudioObjectPropertyScopeGlobal, kAudioObjectPropertyElementMain };
            AudioObjectPropertyAddress nameProp = { kAudioObjectPropertyName, kAudioObjectPropertyScopeGlobal, kAudioObjectPropertyElementMain };
            AudioObjectGetPropertyData(devs[i], &uidProp, 0, NULL, &s1, &uidRef);
            AudioObjectGetPropertyData(devs[i], &nameProp, 0, NULL, &s2, &nameRef);
            NSString *uid = uidRef ? (__bridge NSString *)uidRef : @"";
            NSString *name = nameRef ? (__bridge NSString *)nameRef : @"Microfone";
            if (!first) quip_buf_append_cstr(jsonBuf, sizeof(jsonBuf), &jn, ",");
            first = NO;
            quip_buf_append_cstr(jsonBuf, sizeof(jsonBuf), &jn, "{\"uid\":\"");
            quip_buf_append_json_str(jsonBuf, sizeof(jsonBuf), &jn, uid.UTF8String);
            quip_buf_append_cstr(jsonBuf, sizeof(jsonBuf), &jn, "\",\"name\":\"");
            quip_buf_append_json_str(jsonBuf, sizeof(jsonBuf), &jn, name.UTF8String);
            quip_buf_append_cstr(jsonBuf, sizeof(jsonBuf), &jn, devs[i] == defaultId ? "\",\"is_default\":true}" : "\",\"is_default\":false}");
            if (uidRef) CFRelease(uidRef);
            if (nameRef) CFRelease(nameRef);
        }
    }
    free(devs);
    quip_buf_append_cstr(jsonBuf, sizeof(jsonBuf), &jn, "]");
    if (!buf || cap == 0) return 0;
    size_t copyN = jn < cap ? jn : cap;
    memcpy(buf, jsonBuf, copyN);
    return (int32_t)copyN;
}

void quip_bridge_set_mic(const uint8_t *uid, size_t uid_len) {
    NSString *s = quip_nsstring(uid, uid_len);
    os_unfair_lock_lock(&g_cfg_lock);
    BOOL same = g_mic_prepared_once && [g_selected_mic_uid isEqualToString:s];
    g_selected_mic_uid = s;
    g_mic_prepared_once = YES;
    os_unfair_lock_unlock(&g_cfg_lock);
    if (same) return;
    if (g_audio_queue) {
        dispatch_async(g_audio_queue, ^{
            if (!atomic_load_explicit(&g_capturing, memory_order_acquire)) {
                quip_hal_prepare_on_audio_queue();
            }
        });
    }
}

void quip_bridge_get_wave_bars(float *bars, size_t count) {
    if (!bars || count == 0) return;
    double now = quip_monotonic_sec();

    os_unfair_lock_lock(&g_wave_lock);
    float dt = (g_wave_last_tick_sec > 0.0) ? (float)(now - g_wave_last_tick_sec) : 0.016f;
    if (dt < 0.002f) dt = 0.002f;
    if (dt > 0.050f) dt = 0.050f;
    g_wave_last_tick_sec = now;

    // Decay target smoothly if no PCM arrived in >90ms (silence or initial hardware wake)
    float target = g_voice_target;
    if ((now - g_voice_last_pcm_sec) > 0.09) {
        target *= expf(-dt / 0.08f);
        g_voice_target = target;
    }

    // Fast responsive attack, silky glide release (independent of 60Hz/120Hz frame rate)
    float envTau = (target > g_voice_env) ? 0.026f : 0.115f;
    float envAlpha = 1.0f - expf(-dt / envTau);
    g_voice_env += (target - g_voice_env) * envAlpha;

    // Continuous harmonic liquid wave phase across the 11 symmetric bars
    g_wave_phase += dt * (4.4f + g_voice_env * 7.2f + g_voice_flux * 3.8f);
    if (g_wave_phase > 6283.185f) g_wave_phase -= 6283.185f;

    for (int b = 0; b < QUIP_WAVE_BARS; b++) {
        float d = fabsf((float)b - 5.0f) / 5.0f;
        float bell = 1.0f - 0.58f * d * d;
        float w1 = 0.5f + 0.5f * sinf(g_wave_phase - (float)b * 0.62f);
        float w2 = 0.5f + 0.5f * sinf(g_wave_phase * 1.618f + (float)b * 0.94f);
        float ripple = 0.56f * w1 + 0.44f * w2;
        float idleShimmer = (0.045f + 0.065f * w1) * bell;
        float voiceDrive = g_voice_env * bell * (0.34f + 0.66f * ripple);
        float desired = fminf(1.0f, idleShimmer + voiceDrive);
        float cur = g_wave_bars[b];
        float barTau = (desired > cur) ? 0.024f : 0.095f;
        float barAlpha = 1.0f - expf(-dt / barTau);
        g_wave_bars[b] = cur + (desired - cur) * barAlpha;
    }

    for (size_t i = 0; i < count; i++) {
        bars[i] = (i < QUIP_WAVE_BARS) ? g_wave_bars[i] : 0.0f;
    }
    os_unfair_lock_unlock(&g_wave_lock);
}

void quip_bridge_configure_asr(const uint8_t *pack_id, size_t pack_id_len,
                               const uint8_t *lang_mode, size_t lang_mode_len,
                               int32_t standby_idle_sec, int32_t sound_cues) {
    NSString *p = quip_nsstring(pack_id, pack_id_len);
    NSString *l = quip_nsstring(lang_mode, lang_mode_len);
    BOOL packChanged = NO;
    BOOL standbyChanged = NO;
    os_unfair_lock_lock(&g_cfg_lock);
    if (p.length > 0 && ![g_pack_id isEqualToString:p]) {
        g_pack_id = p;
        packChanged = YES;
    }
    if (l.length > 0) g_lang_mode = l;
    if (g_standby_idle_sec != standby_idle_sec) {
        g_standby_idle_sec = standby_idle_sec;
        standbyChanged = YES;
    }
    g_sound_cues = sound_cues;
    os_unfair_lock_unlock(&g_cfg_lock);
    if (packChanged) {
        os_unfair_lock_lock(&g_status_lock);
        g_cached_ready_pack = nil;
        os_unfair_lock_unlock(&g_status_lock);
    }
    if (standbyChanged && g_asr_queue) {
        dispatch_async(g_asr_queue, ^{
            if (g_asr_models && !g_models_hibernated && !g_session_active && !g_capturing) {
                quip_schedule_hibernate_on_asr_queue();
            }
        });
    }
}

void quip_bridge_set_bias_context(const uint8_t *title, size_t title_len,
                                  const uint8_t *caption, size_t caption_len,
                                  const uint8_t *desc, size_t desc_len) {
    NSString *t = quip_nsstring(title, title_len);
    NSString *c = quip_nsstring(caption, caption_len);
    NSString *d = quip_nsstring(desc, desc_len);
    os_unfair_lock_lock(&g_cfg_lock);
    g_bias_title = t;
    g_bias_caption = c;
    g_bias_desc = d;
    os_unfair_lock_unlock(&g_cfg_lock);
}

void quip_bridge_prewarm_asr(void) {
    if (!g_asr_queue) return;
    os_unfair_lock_lock(&g_cfg_lock);
    NSString *packId = [g_pack_id copy];
    NSString *langMode = [g_lang_mode copy];
    os_unfair_lock_unlock(&g_cfg_lock);
    dispatch_async(g_asr_queue, ^{
        BOOL needLid = [[langMode uppercaseString] isEqualToString:@"AUTO"];
        if (quip_ensure_models_loaded_on_asr_queue(packId, needLid)) {
            quip_schedule_hibernate_on_asr_queue();
        }
    });
}

void quip_bridge_hibernate_asr(void) {
    if (!g_asr_queue) return;
    dispatch_async(g_asr_queue, ^{
        quip_hibernate_on_asr_queue();
    });
}

int32_t quip_bridge_engine_status(uint8_t *buf, size_t cap) {
    os_unfair_lock_lock(&g_cfg_lock);
    NSString *packId = g_pack_id ?: @"en-es-it-pt";
    os_unfair_lock_unlock(&g_cfg_lock);

    os_unfair_lock_lock(&g_status_lock);
    BOOL needStat = (!g_cached_ready_pack || ![g_cached_ready_pack isEqualToString:packId]);
    BOOL packReady = g_cached_pack_ready;
    NSString *stName = [g_engine_state_name copy] ?: @"standby";
    NSString *langsSnap = [g_supported_langs copy] ?: @"";
    NSString *errSnap = [g_engine_error copy] ?: @"";
    BOOL hasVad = g_has_vad;
    BOOL hasLid = g_has_lid;
    BOOL hasPara = g_has_para;
    os_unfair_lock_unlock(&g_status_lock);

    if (needStat) {
        packReady = NO;
        if (g_models_dir) {
            NSString *p = [g_models_dir stringByAppendingPathComponent:[NSString stringWithFormat:@"%@.tzf", packId]];
            struct stat st;
            packReady = (stat(p.fileSystemRepresentation, &st) == 0 && st.st_size > 1000000);
        }
        os_unfair_lock_lock(&g_status_lock);
        g_cached_ready_pack = [packId copy];
        g_cached_pack_ready = packReady;
        os_unfair_lock_unlock(&g_status_lock);
    }

    char jsonBuf[2048];
    size_t jn = 0;
    char hdr[160];
    quip_buf_append_cstr(jsonBuf, sizeof(jsonBuf), &jn, "{\"state\":\"");
    quip_buf_append_json_str(jsonBuf, sizeof(jsonBuf), &jn, stName.UTF8String);
    quip_buf_append_cstr(jsonBuf, sizeof(jsonBuf), &jn, "\",\"pack\":\"");
    quip_buf_append_json_str(jsonBuf, sizeof(jsonBuf), &jn, packId.UTF8String);
    int hl = snprintf(hdr, sizeof(hdr), "\",\"pack_ready\":%s,\"ram_mb\":%.1f,\"version\":%u,\"langs\":\"",
                      packReady ? "true" : "false", quip_process_rss_mb(), tinyasr_version());
    if (hl > 0) quip_buf_append(jsonBuf, sizeof(jsonBuf), &jn, hdr, (size_t)hl);
    quip_buf_append_json_str(jsonBuf, sizeof(jsonBuf), &jn, langsSnap.UTF8String);
    int fl = snprintf(hdr, sizeof(hdr), "\",\"has_vad\":%s,\"has_lid\":%s,\"has_para\":%s,\"error\":\"",
                      hasVad ? "true" : "false", hasLid ? "true" : "false", hasPara ? "true" : "false");
    if (fl > 0) quip_buf_append(jsonBuf, sizeof(jsonBuf), &jn, hdr, (size_t)fl);
    quip_buf_append_json_str(jsonBuf, sizeof(jsonBuf), &jn, errSnap.UTF8String);
    quip_buf_append_cstr(jsonBuf, sizeof(jsonBuf), &jn, "\"}");
    if (!buf || cap == 0) return 0;
    size_t copyN = jn < cap ? jn : cap;
    memcpy(buf, jsonBuf, copyN);
    return (int32_t)copyN;
}

int32_t quip_bridge_unpack_bundled_models(void) {
    if (!g_asr_queue) return quip_unpack_bundled_models_sync(YES) ? 1 : 0;
    __block BOOL ok = NO;
    dispatch_sync(g_asr_queue, ^{
        ok = quip_unpack_bundled_models_sync(YES);
    });
    return ok ? 1 : 0;
}

// ---------------------------------------------------------------------------
// Minimal-byte resumable HTTP/3 model downloader (inline zlib inflate + ETag/Range)
// ---------------------------------------------------------------------------

@interface QuipDownloadState : NSObject {
@public
    z_stream _zs;
}
@property (nonatomic, copy) NSString *packId;
@property (nonatomic, copy) NSString *dstPath;
@property (nonatomic, copy) NSString *partPath;
@property (nonatomic, copy) NSString *etagPath;
@property (nonatomic, copy) NSString *tmpOutPath;
@property (nonatomic, copy) NSString *etag;
@property (nonatomic, assign) int partFd;
@property (nonatomic, assign) int outFd;
@property (nonatomic, assign) uint64_t resumeOffset;
@property (nonatomic, assign) BOOL inlineInflate;
@property (nonatomic, assign) BOOL inflateActive;
@property (nonatomic, assign) BOOL inflateDone;
@property (nonatomic, assign) BOOL partWriteFailed;
@property (nonatomic, assign) BOOL retried416;
@property (nonatomic, assign) int64_t statusCode;
@property (nonatomic, assign) int64_t txBytes;
@property (nonatomic, assign) int64_t rxBytes;
@property (nonatomic, assign) double startSec;
@property (nonatomic, copy) NSString *protocolName;
@end

@implementation QuipDownloadState
- (instancetype)init {
    self = [super init];
    if (self) {
        _partFd = -1;
        _outFd = -1;
        _protocolName = @"";
    }
    return self;
}
- (void)closeFiles {
    if (_inflateActive) {
        inflateEnd(&_zs);
        _inflateActive = NO;
    }
    if (_partFd >= 0) { close(_partFd); _partFd = -1; }
    if (_outFd >= 0) { close(_outFd); _outFd = -1; }
}
- (void)dealloc {
    [self closeFiles];
}
@end

@interface QuipPackDownloader : NSObject <NSURLSessionDataDelegate, NSURLSessionTaskDelegate>
@end

static os_unfair_lock g_dl_lock = OS_UNFAIR_LOCK_INIT;
static NSMutableDictionary<NSNumber *, QuipDownloadState *> *g_dl_tasks = nil;
static NSMutableSet<NSString *> *g_dl_active_packs = nil;
static NSURLSession *g_dl_session = nil;
static QuipPackDownloader *g_dl_delegate = nil;

static void quip_emit_download_status(NSString *packId, const char *status,
                                      int64_t txBytes, int64_t rxBytes, const char *proto) {
    char buf[512];
    size_t n = 0;
    quip_buf_append_cstr(buf, sizeof(buf), &n, "{\"pack\":\"");
    quip_buf_append_json_str(buf, sizeof(buf), &n, packId.UTF8String);
    char tail[192];
    int tl = snprintf(tail, sizeof(tail), "\",\"status\":\"%s\",\"tx_bytes\":%lld,\"rx_bytes\":%lld,\"proto\":\"%s\"}",
                      status, (long long)txBytes, (long long)rxBytes, proto ? proto : "");
    if (tl > 0) quip_buf_append(buf, sizeof(buf), &n, tail, (size_t)tl);
    quip_push_event_bytes(QUIP_EV_MODEL_DOWNLOAD, buf, n);
}

static BOOL quip_write_all_fd(int fd, const uint8_t *buf, size_t len) {
    size_t done = 0;
    while (done < len) {
        ssize_t w = write(fd, buf + done, len - done);
        if (w < 0) {
            if (errno == EINTR) continue;
            return NO;
        }
        if (w == 0) return NO;
        done += (size_t)w;
    }
    return YES;
}

static void quip_start_download_task(NSString *packId, NSURL *url, BOOL retried416);

@implementation QuipPackDownloader
- (QuipDownloadState *)stateForTask:(NSURLSessionTask *)task {
    os_unfair_lock_lock(&g_dl_lock);
    QuipDownloadState *st = g_dl_tasks[@(task.taskIdentifier)];
    os_unfair_lock_unlock(&g_dl_lock);
    return st;
}

- (void)URLSession:(NSURLSession *)session
          dataTask:(NSURLSessionDataTask *)dataTask
didReceiveResponse:(NSURLResponse *)response
 completionHandler:(void (^)(NSURLSessionResponseDisposition))completionHandler {
    (void)session;
    QuipDownloadState *st = [self stateForTask:dataTask];
    if (!st) {
        completionHandler(NSURLSessionResponseCancel);
        return;
    }
    NSHTTPURLResponse *http = [response isKindOfClass:[NSHTTPURLResponse class]] ? (NSHTTPURLResponse *)response : nil;
    st.statusCode = http ? http.statusCode : 0;

    if (st.statusCode == 304) {
        completionHandler(NSURLSessionResponseCancel);
        return;
    }
    if (st.statusCode == 416 && !st.retried416) {
        completionHandler(NSURLSessionResponseCancel);
        return;
    }
    if (st.statusCode != 200 && st.statusCode != 206) {
        completionHandler(NSURLSessionResponseCancel);
        return;
    }

    NSString *etag = [http valueForHTTPHeaderField:@"ETag"];
    if (etag.length > 0) {
        st.etag = etag;
        [etag writeToFile:st.etagPath atomically:YES encoding:NSUTF8StringEncoding error:nil];
    }

    if (st.statusCode == 200) {
        // Server restarted from byte 0: truncate partial file and enable inline zlib inflate!
        st.resumeOffset = 0;
        st.partFd = open(st.partPath.fileSystemRepresentation, O_CREAT | O_TRUNC | O_WRONLY, 0644);
        st.outFd = open(st.tmpOutPath.fileSystemRepresentation, O_CREAT | O_TRUNC | O_WRONLY, 0644);
        if (st.partFd >= 0 && st.outFd >= 0) {
            memset(&st->_zs, 0, sizeof(z_stream));
            if (inflateInit2(&st->_zs, 16 + MAX_WBITS) == Z_OK) {
                st.inflateActive = YES;
                st.inlineInflate = YES;
            }
        }
    } else {
        // 206 Partial Content: append remaining bytes onto existing .part file.
        st.partFd = open(st.partPath.fileSystemRepresentation, O_CREAT | O_APPEND | O_WRONLY, 0644);
        st.inlineInflate = NO;
    }

    if (st.partFd < 0) {
        completionHandler(NSURLSessionResponseCancel);
        return;
    }
    completionHandler(NSURLSessionResponseAllow);
}

- (void)URLSession:(NSURLSession *)session dataTask:(NSURLSessionDataTask *)dataTask didReceiveData:(NSData *)data {
    (void)session;
    QuipDownloadState *st = [self stateForTask:dataTask];
    if (!st || st.partFd < 0 || data.length == 0) return;

    if (!quip_write_all_fd(st.partFd, (const uint8_t *)data.bytes, data.length)) {
        st.partWriteFailed = YES;
    }
    if (st.inlineInflate && st.inflateActive && st.outFd >= 0) {
        uint8_t outBuf[65536];
        st->_zs.next_in = (Bytef *)data.bytes;
        st->_zs.avail_in = (uInt)data.length;
        while (st->_zs.avail_in > 0) {
            if (st.inflateDone) {
                // Support concatenated multi-member RFC 1952 gzip streams.
                if (inflateReset(&st->_zs) != Z_OK) {
                    st.inlineInflate = NO;
                    break;
                }
                st.inflateDone = NO;
            }
            st->_zs.next_out = outBuf;
            st->_zs.avail_out = sizeof(outBuf);
            int rc = inflate(&st->_zs, Z_NO_FLUSH);
            size_t produced = sizeof(outBuf) - st->_zs.avail_out;
            if (produced > 0 && !quip_write_all_fd(st.outFd, outBuf, produced)) {
                st.inlineInflate = NO;
                break;
            }
            if (rc == Z_STREAM_END) {
                st.inflateDone = YES;
                continue;
            }
            if (rc != Z_OK && rc != Z_BUF_ERROR) {
                st.inlineInflate = NO;
                break;
            }
        }
    }
}

- (void)URLSession:(NSURLSession *)session task:(NSURLSessionTask *)task didFinishCollectingMetrics:(NSURLSessionTaskMetrics *)metrics {
    (void)session;
    QuipDownloadState *st = [self stateForTask:task];
    if (!st) return;
    int64_t tx = 0, rx = 0;
    NSString *proto = @"";
    for (NSURLSessionTaskTransactionMetrics *tm in metrics.transactionMetrics) {
        tx += tm.countOfRequestHeaderBytesSent + tm.countOfRequestBodyBytesSent;
        rx += tm.countOfResponseHeaderBytesReceived + tm.countOfResponseBodyBytesReceived;
        if (tm.networkProtocolName.length > 0) proto = tm.networkProtocolName;
    }
    st.txBytes = tx;
    st.rxBytes = rx;
    st.protocolName = proto;
}

- (void)URLSession:(NSURLSession *)session task:(NSURLSessionTask *)task didCompleteWithError:(NSError *)error {
    (void)session;
    os_unfair_lock_lock(&g_dl_lock);
    QuipDownloadState *st = g_dl_tasks[@(task.taskIdentifier)];
    [g_dl_tasks removeObjectForKey:@(task.taskIdentifier)];
    os_unfair_lock_unlock(&g_dl_lock);
    if (!st) return;

    [st closeFiles];
    NSFileManager *fm = [NSFileManager defaultManager];

    if (st.statusCode == 416 && !st.retried416) {
        [fm removeItemAtPath:st.partPath error:nil];
        [fm removeItemAtPath:st.etagPath error:nil];
        [fm removeItemAtPath:st.tmpOutPath error:nil];
        quip_start_download_task(st.packId, task.originalRequest.URL, YES);
        return;
    }

    BOOL ok = NO;
    if (st.statusCode == 304) {
        struct stat dstSt;
        ok = (stat(st.dstPath.fileSystemRepresentation, &dstSt) == 0 && dstSt.st_size > 1000000);
    } else if (!error && (st.statusCode == 200 || st.statusCode == 206)) {
        if (st.inlineInflate && st.inflateDone) {
            [fm removeItemAtPath:st.dstPath error:nil];
            ok = [fm moveItemAtPath:st.tmpOutPath toPath:st.dstPath error:nil];
        } else if (!st.partWriteFailed) {
            [fm removeItemAtPath:st.tmpOutPath error:nil];
            ok = quip_gunzip_file(st.partPath, st.dstPath);
        } else {
            [fm removeItemAtPath:st.tmpOutPath error:nil];
            ok = NO;
        }
        if (ok) {
            [fm removeItemAtPath:st.partPath error:nil];
            [fm removeItemAtPath:st.etagPath error:nil];
        } else {
            // A completed HTTP 200/206 that failed strict gzip/CRC validation is corrupt; discard it so retries recover.
            [fm removeItemAtPath:st.partPath error:nil];
            [fm removeItemAtPath:st.etagPath error:nil];
        }
    } else {
        // Keep .part and .etag on interruption so the next attempt resumes from the exact missing byte!
        [fm removeItemAtPath:st.tmpOutPath error:nil];
    }

    os_unfair_lock_lock(&g_dl_lock);
    [g_dl_active_packs removeObject:st.packId];
    os_unfair_lock_unlock(&g_dl_lock);

    if (ok) {
        os_unfair_lock_lock(&g_status_lock);
        g_cached_ready_pack = nil;
        os_unfair_lock_unlock(&g_status_lock);
    }
    double elapsedMs = (quip_monotonic_sec() - st.startSec) * 1000.0;
    quip_log("download %s %s in %.1f ms (http=%lld proto=%s tx=%lldB rx=%lldB resume=%lluB inline_gz=%d)",
             st.packId.UTF8String, ok ? "done" : "error", elapsedMs, (long long)st.statusCode,
             st.protocolName.UTF8String ?: "", (long long)st.txBytes, (long long)st.rxBytes,
             (unsigned long long)st.resumeOffset, st.inlineInflate ? 1 : 0);
    quip_emit_download_status(st.packId, ok ? "done" : "error", st.txBytes, st.rxBytes, st.protocolName.UTF8String);
}
@end

static NSURLSession *quip_download_session(void) {
    static dispatch_once_t onceToken;
    dispatch_once(&onceToken, ^{
        NSURLSessionConfiguration *cfg = [NSURLSessionConfiguration ephemeralSessionConfiguration];
        cfg.URLCache = nil;
        cfg.HTTPCookieStorage = nil;
        cfg.HTTPCookieAcceptPolicy = NSHTTPCookieAcceptPolicyNever;
        cfg.HTTPShouldSetCookies = NO;
        cfg.HTTPAdditionalHeaders = @{ @"Accept-Encoding": @"identity" };
        cfg.waitsForConnectivity = NO;
        cfg.allowsExpensiveNetworkAccess = YES;
        cfg.timeoutIntervalForRequest = 20.0;
        cfg.timeoutIntervalForResource = 300.0;
        g_dl_delegate = [[QuipPackDownloader alloc] init];
        g_dl_tasks = [NSMutableDictionary dictionary];
        g_dl_active_packs = [NSMutableSet set];
        g_dl_session = [NSURLSession sessionWithConfiguration:cfg delegate:g_dl_delegate delegateQueue:nil];
    });
    return g_dl_session;
}

static void quip_start_download_task(NSString *packId, NSURL *url, BOOL retried416) {
    NSString *dst = [g_models_dir stringByAppendingPathComponent:[NSString stringWithFormat:@"%@.tzf", packId]];
    NSString *part = [g_models_dir stringByAppendingPathComponent:[NSString stringWithFormat:@"%@.tzf.gz.part", packId]];
    NSString *etagPath = [g_models_dir stringByAppendingPathComponent:[NSString stringWithFormat:@"%@.tzf.gz.etag", packId]];
    NSString *tmpOut = [dst stringByAppendingString:@".tmp"];

    struct stat partSt;
    uint64_t resumeOff = 0;
    NSString *etag = nil;
    if (!retried416 && stat(part.fileSystemRepresentation, &partSt) == 0 && partSt.st_size > 0) {
        resumeOff = (uint64_t)partSt.st_size;
        etag = [[NSString stringWithContentsOfFile:etagPath encoding:NSUTF8StringEncoding error:nil]
            stringByTrimmingCharactersInSet:[NSCharacterSet whitespaceAndNewlineCharacterSet]];
    }

    NSMutableURLRequest *req = [NSMutableURLRequest requestWithURL:url
                                                       cachePolicy:NSURLRequestReloadIgnoringLocalCacheData
                                                   timeoutInterval:20.0];
    req.HTTPShouldHandleCookies = NO;
    if (@available(macOS 11.3, *)) {
        req.assumesHTTP3Capable = YES;
    }
    if (resumeOff > 0) {
        [req setValue:[NSString stringWithFormat:@"bytes=%llu-", (unsigned long long)resumeOff] forHTTPHeaderField:@"Range"];
        if (etag.length > 0) {
            [req setValue:etag forHTTPHeaderField:@"If-Range"];
        }
    }

    QuipDownloadState *st = [[QuipDownloadState alloc] init];
    st.packId = packId;
    st.dstPath = dst;
    st.partPath = part;
    st.etagPath = etagPath;
    st.tmpOutPath = tmpOut;
    st.etag = etag;
    st.resumeOffset = resumeOff;
    st.retried416 = retried416;
    st.startSec = quip_monotonic_sec();

    NSURLSession *sess = quip_download_session();
    NSURLSessionDataTask *task = [sess dataTaskWithRequest:req];
    os_unfair_lock_lock(&g_dl_lock);
    g_dl_tasks[@(task.taskIdentifier)] = st;
    os_unfair_lock_unlock(&g_dl_lock);
    [task resume];
}

void quip_bridge_download_pack(const uint8_t *pack_id, size_t pack_id_len,
                               const uint8_t *url, size_t url_len) {
    NSString *packId = quip_nsstring(pack_id, pack_id_len);
    NSString *urlStr = quip_nsstring(url, url_len);
    NSURL *nsUrl = [NSURL URLWithString:urlStr];
    if (!nsUrl || packId.length == 0 || !g_models_dir) return;

    // Zero network bytes if pack is already installed and valid on disk.
    NSString *dst = [g_models_dir stringByAppendingPathComponent:[NSString stringWithFormat:@"%@.tzf", packId]];
    struct stat dstSt;
    if (stat(dst.fileSystemRepresentation, &dstSt) == 0 && dstSt.st_size > 1000000) {
        quip_log("download %s skipped (already installed, 0 network bytes)", packId.UTF8String);
        quip_emit_download_status(packId, "done", 0, 0, "local");
        return;
    }

    (void)quip_download_session();
    os_unfair_lock_lock(&g_dl_lock);
    if ([g_dl_active_packs containsObject:packId]) {
        os_unfair_lock_unlock(&g_dl_lock);
        return;
    }
    [g_dl_active_packs addObject:packId];
    os_unfair_lock_unlock(&g_dl_lock);

    quip_emit_download_status(packId, "downloading", 0, 0, "");
    quip_start_download_task(packId, nsUrl, NO);
}

void quip_bridge_begin_capture(void) {
    dispatch_async(dispatch_get_main_queue(), ^{
        quip_start_audio_capture_internal();
    });
}

void quip_bridge_finish_capture(void) {
    dispatch_async(dispatch_get_main_queue(), ^{
        quip_finish_capture_internal();
    });
}

void quip_bridge_cancel_capture(void) {
    dispatch_async(dispatch_get_main_queue(), ^{
        quip_cancel_capture_internal();
    });
}

int32_t quip_bridge_get_live_preview(uint8_t *buf, size_t cap) {
    os_unfair_lock_lock(&g_wave_lock);
    NSString *p = g_live_preview ?: @"";
    os_unfair_lock_unlock(&g_wave_lock);
    return quip_copy_nsstring(p, buf, cap);
}

static BOOL quip_should_auto_paste(BOOL isSecure, BOOL axTrusted, size_t textLen,
                                   NSString *bundleId, NSString *selfBundle, BOOL editable) {
    if (isSecure || !axTrusted || textLen == 0) return NO;
    BOOL isSelf = selfBundle.length > 0 && [bundleId isEqualToString:selfBundle];
    return !isSelf || editable;
}

uint64_t quip_bridge_deliver_text(const uint8_t *text, size_t text_len,
                                  int32_t auto_watch_corrections,
                                  uint8_t *out_app, size_t out_app_cap) {
    NSString *str = quip_nsstring(text, text_len);
    NSPasteboard *pb = [NSPasteboard generalPasteboard];
    [pb clearContents];
    [pb setString:str forType:NSPasteboardTypeString];

    // Wait up to 45 ms for the bounded AX snapshot on g_aux_queue so slow Electron/Chrome tabs never stall Cmd+V.
    uint64_t wantSeq = atomic_load_explicit(&g_focus_req_seq, memory_order_acquire);
    if (g_focus_sem && atomic_load_explicit(&g_focus_done_seq, memory_order_acquire) < wantSeq) {
        dispatch_time_t deadline = dispatch_time(DISPATCH_TIME_NOW, 45 * NSEC_PER_MSEC);
        while (atomic_load_explicit(&g_focus_done_seq, memory_order_acquire) < wantSeq) {
            if (dispatch_semaphore_wait(g_focus_sem, deadline) != 0) {
                quip_log("deliver_text: AX snapshot exceeded 45ms budget, proceeding without stall");
                break;
            }
        }
    }

    os_unfair_lock_lock(&g_focus_lock);
    AXUIElementRef elem = g_focus_elem ? (AXUIElementRef)CFRetain(g_focus_elem) : NULL;
    BOOL editable = g_focus_editable;
    BOOL isSecure = g_focus_is_secure;
    NSString *appName = [g_focus_app_name copy] ?: @"";
    NSString *bundleId = [g_focus_bundle_id copy] ?: @"";
    NSString *prefix = [g_focus_prefix copy] ?: @"";
    NSString *suffix = [g_focus_suffix copy] ?: @"";
    os_unfair_lock_unlock(&g_focus_lock);

    // Auto-paste into any active app unless focus is a password field or non-editable Quip window.
    NSString *selfBundle = [[NSBundle mainBundle] bundleIdentifier] ?: @"";
    BOOL canPaste = quip_should_auto_paste(isSecure, AXIsProcessTrusted(), str.length, bundleId, selfBundle, editable);

    uint32_t mode = QUIP_DELIVER_CLIPBOARD;
    if (canPaste) {
        if (!g_paste_ev_src) {
            g_paste_ev_src = CGEventSourceCreate(kCGEventSourceStateHIDSystemState);
        }
        CGEventRef down = CGEventCreateKeyboardEvent(g_paste_ev_src, (CGKeyCode)kVK_ANSI_V, true);
        CGEventRef up   = CGEventCreateKeyboardEvent(g_paste_ev_src, (CGKeyCode)kVK_ANSI_V, false);
        CGEventSetFlags(down, kCGEventFlagMaskCommand);
        CGEventSetFlags(up, kCGEventFlagMaskCommand);
        CGEventPost(kCGHIDEventTap, down);
        CGEventPost(kCGHIDEventTap, up);
        CFRelease(down);
        CFRelease(up);
        mode = QUIP_DELIVER_PASTED;

        if (auto_watch_corrections && editable && elem) {
            quip_begin_correction_watch(elem, bundleId, prefix, suffix, str);
        }
    }

    if (elem) CFRelease(elem);

    os_unfair_lock_lock(&g_cfg_lock);
    int32_t soundCues = g_sound_cues;
    os_unfair_lock_unlock(&g_cfg_lock);
    if (soundCues) quip_bridge_play_cue(1);

    uint32_t appLen = (uint32_t)quip_copy_nsstring(appName.length > 0 ? appName : @"Area de transferencia", out_app, out_app_cap);
    return ((uint64_t)mode << 32) | (uint64_t)appLen;
}

void quip_bridge_copy_clipboard(const uint8_t *text, size_t text_len) {
    NSString *str = quip_nsstring(text, text_len);
    NSPasteboard *pb = [NSPasteboard generalPasteboard];
    [pb clearContents];
    [pb setString:str forType:NSPasteboardTypeString];
}

void quip_bridge_set_tray_state(int32_t state) {
    dispatch_async(dispatch_get_main_queue(), ^{
        if (!g_status_item || !g_status_item.button) return;
        NSImage *img = g_tray_img_idle;
        if (state == 1 && g_tray_img_rec) img = g_tray_img_rec;
        else if (state == 2 && g_tray_img_busy) img = g_tray_img_busy;
        if (!img) {
            NSString *sym = (state == 1) ? @"waveform.circle.fill" : ((state == 2) ? @"ellipsis.circle" : @"waveform");
            img = [NSImage imageWithSystemSymbolName:sym accessibilityDescription:@"Quip"];
            [img setTemplate:YES];
        }
        if (img) g_status_item.button.image = img;
    });
}

void quip_bridge_set_dock_visible(int32_t visible) {
    BOOL want = (visible != 0);
    if ([NSThread isMainThread]) {
        quip_apply_dock_visibility_on_main(want);
    } else {
        dispatch_async(dispatch_get_main_queue(), ^{
            quip_apply_dock_visibility_on_main(want);
        });
    }
}

void quip_bridge_reveal_path(const uint8_t *path, size_t path_len) {
    NSString *p = quip_nsstring(path, path_len);
    if (p.length == 0) return;
    NSURL *url = [NSURL fileURLWithPath:p];
    [[NSWorkspace sharedWorkspace] activateFileViewerSelectingURLs:@[url]];
}

void quip_bridge_activate_app(void) {
    dispatch_async(dispatch_get_main_queue(), ^{
        [NSApp activateIgnoringOtherApps:YES];
    });
}

void quip_bridge_play_cue(int32_t kind) {
    dispatch_async(dispatch_get_main_queue(), ^{
        NSSound *snd = nil;
        if (kind == 0) {
            if (!g_snd_start) g_snd_start = [[NSSound soundNamed:@"Tink"] copy];
            snd = g_snd_start;
        } else if (kind == 1) {
            if (!g_snd_done) g_snd_done = [[NSSound soundNamed:@"Pop"] copy];
            snd = g_snd_done;
        } else {
            if (!g_snd_cancel) g_snd_cancel = [[NSSound soundNamed:@"Basso"] copy];
            snd = g_snd_cancel;
        }
        if (snd) {
            [snd stop];
            snd.volume = 0.25f;
            [snd play];
        }
    });
}

int32_t quip_bridge_get_home_dir(uint8_t *buf, size_t cap) {
    return quip_copy_nsstring(NSHomeDirectory(), buf, cap);
}

int64_t quip_bridge_now_ms(void) {
    return quip_wall_ms();
}

int32_t quip_bridge_get_focused_context(uint8_t *buf, size_t cap) {
    os_unfair_lock_lock(&g_focus_lock);
    NSString *prefix = g_focus_prefix.length > 240
        ? [g_focus_prefix substringFromIndex:g_focus_prefix.length - 240]
        : (g_focus_prefix ?: @"");
    NSString *bundle = g_focus_bundle_id ?: @"";
    os_unfair_lock_unlock(&g_focus_lock);
    char jsonBuf[2048];
    size_t jn = 0;
    quip_buf_append_cstr(jsonBuf, sizeof(jsonBuf), &jn, "{\"prefix\":\"");
    quip_buf_append_json_str(jsonBuf, sizeof(jsonBuf), &jn, prefix.UTF8String);
    quip_buf_append_cstr(jsonBuf, sizeof(jsonBuf), &jn, "\",\"bundle\":\"");
    quip_buf_append_json_str(jsonBuf, sizeof(jsonBuf), &jn, bundle.UTF8String);
    quip_buf_append_cstr(jsonBuf, sizeof(jsonBuf), &jn, "\"}");
    if (!buf || cap == 0) return 0;
    size_t copyN = jn < cap ? jn : cap;
    memcpy(buf, jsonBuf, copyN);
    return (int32_t)copyN;
}

void quip_bridge_overlay_origin(float w, float h, float *xy_out, size_t xy_cap) {
    (void)h;
    if (!xy_out || xy_cap < 2) return;
    NSScreen *target = [NSScreen mainScreen];
    NSArray<NSScreen *> *screens = [NSScreen screens];
    if (screens.count > 0) {
        NSPoint mouse = [NSEvent mouseLocation];
        for (NSScreen *scr in screens) {
            if (NSPointInRect(mouse, scr.frame)) {
                target = scr;
                break;
            }
        }
        if (!target) target = screens[0];
    }
    if (target) {
        NSRect vf = target.visibleFrame;
        xy_out[0] = (float)(vf.origin.x + (vf.size.width - (CGFloat)w) * 0.5);
        xy_out[1] = (float)(vf.origin.y + 18.0);
        return;
    }
    // Fallback before NSApp initializes NSScreen: query CoreGraphics main display bounds directly!
    CGRect bounds = CGDisplayBounds(CGMainDisplayID());
    if (bounds.size.width > 0.0) {
        xy_out[0] = (float)((bounds.size.width - (CGFloat)w) * 0.5);
        xy_out[1] = 74.0f;
    } else {
        xy_out[0] = 660.0f;
        xy_out[1] = 74.0f;
    }
}

void quip_bridge_relaunch_app(void) {
    NSString *bundlePath = [[NSBundle mainBundle] bundlePath];
    if (!bundlePath || ![bundlePath hasSuffix:@".app"]) {
        bundlePath = @"dist/Quip.app";
    }
    quip_log("relaunching %s now", bundlePath.UTF8String);
    NSString *cmd = [NSString stringWithFormat:@"sleep 0.25 && open -n \"%@\"", bundlePath];
    NSTask *task = [[NSTask alloc] init];
    task.executableURL = [NSURL fileURLWithPath:@"/bin/sh"];
    task.arguments = @[@"-c", cmd];
    [task launchAndReturnError:nil];
    if (g_status_item) {
        [[NSStatusBar systemStatusBar] removeStatusItem:g_status_item];
        g_status_item = nil;
    }
    _exit(0);
}

void quip_bridge_trim_memory(void) {
    // Wait briefly so any just-closed Metal window/IOSurface finishes releasing, then purge malloc & mmap scratch.
    dispatch_after(dispatch_time(DISPATCH_TIME_NOW, 180 * NSEC_PER_MSEC), dispatch_get_global_queue(QOS_CLASS_UTILITY, 0), ^{
        os_unfair_lock_lock(&g_audio_lock);
        BOOL busy = g_capturing;
        os_unfair_lock_unlock(&g_audio_lock);
        if (!busy && g_asr_queue) {
            dispatch_async(g_asr_queue, ^{
                if (!g_session_active && !g_capturing) {
                    quip_rust_trim_mmap_cache((g_asr_models && !g_models_hibernated) ? (1024UL * 1024UL) : 0);
                    quip_trim_malloc_zones();
                    quip_log("memory trimmed (footprint=%.1fMB)", quip_process_rss_mb());
                }
            });
        } else {
            quip_trim_malloc_zones();
            quip_log("memory trimmed (footprint=%.1fMB)", quip_process_rss_mb());
        }
    });
}
