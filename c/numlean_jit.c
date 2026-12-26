/*
Copyright (c) 2026 NumLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
*/
/* The host JIT of NumLean's kernel language: `NumLean/Kernel/Host/Jit.lean` for the design, `docs/TRUSTED.md` and
   the docstring of `Host.Jit.launchWith` for what is trusted of this file. With
   `NumLean/Kernel/Host/Jit/System.lean`, the only code of the JIT that depends on the operating system (Linux:
   `dlopen`, `flock`, `pthread`).

   **What a JIT kernel is.** A shared library compiled at run time from one C text (`Host.Jit.text`, in Lean) that
   defines two functions and its own text, and refers to no symbol outside itself:

     size_t  numlean_jit_entry(size_t args, size_t phase, size_t);  the entry of the kernel (`Host.Jit.entryPiece`): it
                                                                    reads the arguments of a launch from Lean's
                                                                    objects and knows the address of the body, the
                                                                    groups lo .. hi-1 of a launch (`Host.bodyText`)
     void    numlean_jit_init(void* const* fns, size_t n);          the functions of the process it may call
     const char numlean_jit_text[]; const size_t numlean_jit_text_len;   the text it was compiled from (the source
                                                                    without these two, `Host.Jit.textSymbol`)

   `fns` is `g_fns` below: the panic of the Lean runtime and the functions of the C library that the dialect of the
   host calls (`Dialect.hostBuiltins`), in the order of `Host.Jit.fnNames`. The text calls them through that table, so
   the library has no undefined symbol (a DLL on Windows may have none) and calls the very functions the
   precompiled kernels of this process call (the C library linked into it): the same bits.

   **What this file does.** `numlean_jit_load_checked` loads such a library, compares the text it holds with the
   text of the kernel, and returns the address of its entry; `numlean_jit_find`, `numlean_jit_add` are the table of
   the process from keys (strings) to entries and their texts (an entry is found only for its own text), which holds
   the entries of the libraries loaded at run time, and those that a module registers when it is initialised, without their
   texts (`numlean_jit_register`, `Host/Jit/Register.lean`); `numlean_jit_key_lock`, `numlean_jit_key_unlock` the lock of one key in the process,
   `numlean_jit_file_lock`, `numlean_jit_file_unlock` the lock of a file between processes (`flock`), under which a
   key is resolved (compiled or loaded) once; a cell (`numlean_jit_cell_*`) is what is kept of a kernel: the entry and
   the body of each precision, resolved at its first launch; `numlean_jit_memo` keeps what is computed once per kernel
   object; `numlean_jit_prepare` and `numlean_jit_finish` are the launch: the entry reads the arguments and tests
   them, then the body runs on the calling thread or on the pool (`numlean_par_for`, `c/numlean_par.c`). */
#define _GNU_SOURCE
/* The ABI of `IO` and `BaseIO` externs of this Lean: no world argument; `BaseIO α` returns the value itself (a
   `size_t` for `USize`, `lean_box(0)` for `Unit`), `IO α` an ok/error object (`lean_io_result_mk_ok`). */
#include <lean/lean.h>

#include <dlfcn.h>
#include <elf.h>
#include <errno.h>
#include <fcntl.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <unistd.h>
#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdlib.h>
#include <string.h>

#include "numlean_par.h"

typedef uint8_t (*jit_body)(size_t, size_t, size_t);
typedef size_t (*jit_entry_fn)(size_t, size_t, size_t);
typedef void (*jit_init)(void* const*, size_t);

/* ---------------------------------------------------------------------------------------------------------- */
/* The functions of the process that a JIT kernel calls                                                         */
/* ---------------------------------------------------------------------------------------------------------- */

static void jit_panic(const char* msg) { lean_internal_panic(msg); }

/* In the order of `Host.Jit.fnNames` (Lean): the panic, then `Dialect.hostBuiltins` but `fabs`, `sqrt`, `fma`
   (instructions), at `double` then `float`. */
static void* const g_fns[] = {
  (void*)&jit_panic,
  (void*)&exp, (void*)&expf, (void*)&log, (void*)&logf, (void*)&sin, (void*)&sinf,
  (void*)&cos, (void*)&cosf, (void*)&tanh, (void*)&tanhf, (void*)&pow, (void*)&powf,
};
#define JIT_NFNS (sizeof g_fns / sizeof g_fns[0])

/* `Host.Jit.fnCount`: the number of entries the texts expect. */
LEAN_EXPORT size_t numlean_jit_fn_count(lean_obj_arg unit) {
  (void)unit;
  return JIT_NFNS;
}

/* ---------------------------------------------------------------------------------------------------------- */
/* Loading a library                                                                                            */
/* ---------------------------------------------------------------------------------------------------------- */

/* The file `so` is a whole library: a 64-bit ELF file that has every byte its tables of segments and of sections speak of
   (the linkers write the table of sections last). `dlopen` maps the segments without asking: of a file that was cut
   (a disk that was full, a machine that lost its power) it reads pages that are not there, and the process ends with
   SIGBUS. */
static int jit_whole_library(const char* so) {
  int fd = open(so, O_RDONLY | O_CLOEXEC);
  if (fd < 0) return 0;
  struct stat st;
  Elf64_Ehdr h;
  int ok = fstat(fd, &st) == 0 && S_ISREG(st.st_mode) && pread(fd, &h, sizeof h, 0) == (ssize_t)sizeof h &&
           memcmp(h.e_ident, ELFMAG, SELFMAG) == 0 && h.e_ident[EI_CLASS] == ELFCLASS64 &&
           h.e_phentsize == sizeof(Elf64_Phdr);
  uint64_t size = ok ? (uint64_t)st.st_size : 0;
  ok = ok && h.e_phoff <= size && (uint64_t)h.e_phnum * h.e_phentsize <= size - h.e_phoff &&
       h.e_shoff <= size && (uint64_t)h.e_shnum * h.e_shentsize <= size - h.e_shoff;
  for (unsigned i = 0; ok && i < h.e_phnum; i++) {
    Elf64_Phdr p;
    ok = pread(fd, &p, sizeof p, (off_t)(h.e_phoff + (uint64_t)i * sizeof p)) == (ssize_t)sizeof p &&
         p.p_offset <= size && p.p_filesz <= size - p.p_offset;
  }
  close(fd);
  return ok;
}

/* `Host.Jit.fileSync (path : @& String) : IO Unit`: the contents of the file are on the disk when it returns (`fsync`). */
LEAN_EXPORT lean_obj_res numlean_jit_file_sync(b_lean_obj_arg path) {
  int fd = open(lean_string_cstr(path), O_RDONLY | O_CLOEXEC);
  int ok = fd >= 0 && fsync(fd) == 0;
  if (fd >= 0) close(fd);
  if (!ok) return lean_io_result_mk_error(lean_mk_io_user_error(lean_mk_string("NumLean JIT: fsync failed")));
  return lean_io_result_mk_ok(lean_box(0));
}

/* `Host.Jit.loadChecked (so text : @& String) : IO USize`: open the library `so`, if it is whole, then compare the text that the
   library holds itself (`numlean_jit_text`, `numlean_jit_text_len`, `Host.Jit.textSymbol`) with `text` byte for
   byte; when they are equal, give the library the functions of the process and return the address of its entry;
   otherwise close it and return an error. The comparison is on the library that is open: a file replaced after the
   open is not the one compared, and a `dlopen` that gives back a library that the process loaded before from the
   same path (glibc does, whatever the file at the path is now) is compared too. The library stays loaded for the
   life of the process. */
LEAN_EXPORT lean_obj_res numlean_jit_load_checked(b_lean_obj_arg so, b_lean_obj_arg text) {
  if (!jit_whole_library(lean_string_cstr(so)))
    return lean_io_result_mk_error(lean_mk_io_user_error(
        lean_mk_string("NumLean JIT: the file is missing, cut short, or no library")));
  void* h = dlopen(lean_string_cstr(so), RTLD_NOW | RTLD_LOCAL);
  if (!h) {
    const char* e = dlerror();
    return lean_io_result_mk_error(lean_mk_io_user_error(lean_mk_string(e ? e : "dlopen failed")));
  }
  size_t tn = lean_string_size(text) - 1;
  const char* lt = (const char*)dlsym(h, "numlean_jit_text");
  const size_t* ln = (const size_t*)dlsym(h, "numlean_jit_text_len");
  if (!lt || !ln || *ln != tn || memcmp(lt, lean_string_cstr(text), tn) != 0) {
    dlclose(h);
    return lean_io_result_mk_error(lean_mk_io_user_error(
        lean_mk_string("NumLean JIT: the library is not the library of the text of the kernel")));
  }
  jit_init init = (jit_init)dlsym(h, "numlean_jit_init");
  void* entry = dlsym(h, "numlean_jit_entry");
  if (!init || !entry) {
    dlclose(h);
    return lean_io_result_mk_error(lean_mk_io_user_error(
        lean_mk_string("NumLean JIT: the library has no numlean_jit_init or numlean_jit_entry")));
  }
  init(g_fns, JIT_NFNS);
  return lean_io_result_mk_ok(lean_box_usize((size_t)entry));
}

/* `Host.Jit.cpuSupports (t : @& String) : BaseIO Bool`: the CPU has every feature of the comma-separated list `t`
   (`__builtin_cpu_supports` takes a literal: the features it is asked for are listed here; another is "no"). */
static int jit_cpu_feature(const char* f, size_t n) {
#define JIT_FEATURE(s) if (n == sizeof(s) - 1 && memcmp(f, s, n) == 0) return __builtin_cpu_supports(s);
  JIT_FEATURE("avx512f") JIT_FEATURE("avx512bw") JIT_FEATURE("avx512dq") JIT_FEATURE("avx512vl")
  JIT_FEATURE("avx2") JIT_FEATURE("avx") JIT_FEATURE("fma") JIT_FEATURE("sse4.2") JIT_FEATURE("sse2")
#undef JIT_FEATURE
  return 0;
}
LEAN_EXPORT uint8_t numlean_jit_cpu_supports(b_lean_obj_arg t) {
  const char* s = lean_string_cstr(t);
  __builtin_cpu_init();
  int any = 0;
  while (*s) {
    while (*s == ',' || *s == ' ') s++;
    const char* e = s;
    while (*e && *e != ',' && *e != ' ') e++;
    if (e > s) {
      if (!jit_cpu_feature(s, (size_t)(e - s))) return 0;
      any = 1;
    }
    s = e;
  }
  return any;
}

/* `Host.Jit.push64`: `x` as eight bytes, little-endian, after the bytes of `b` (in place when `b` is not shared and
   has the room). */
#if !defined(__BYTE_ORDER__) || __BYTE_ORDER__ != __ORDER_LITTLE_ENDIAN__
#error "numlean_jit_push64 writes the bytes of the host: a little-endian host only"
#endif
LEAN_EXPORT lean_obj_res numlean_jit_push64(lean_obj_arg b, uint64_t x) {
  size_t n = lean_sarray_size(b);
  if (!(lean_is_exclusive(b) && lean_sarray_capacity(b) >= n + 8)) {
    lean_object* r = lean_alloc_sarray(1, n, 2 * (n + 8));
    memcpy(lean_sarray_cptr(r), lean_sarray_cptr(b), n);
    lean_dec(b);
    b = r;
  }
  memcpy(lean_sarray_cptr(b) + n, &x, 8);
  lean_to_sarray(b)->m_size = n + 8;
  return b;
}

/* ---------------------------------------------------------------------------------------------------------- */
/* The table of the process: key -> body                                                                       */
/* ---------------------------------------------------------------------------------------------------------- */

typedef struct {
  char* key;
  size_t len;
  char* text; /* the text of the body: `find` returns the body only for this text; NULL: for every text of the key (`register`) */
  size_t tlen;
  size_t body;
} jit_entry;

static jit_entry* g_tab = NULL; /* open addressing, a power of two */
static size_t g_cap = 0, g_n = 0;
static pthread_mutex_t g_tab_mu = PTHREAD_MUTEX_INITIALIZER;

static uint64_t jit_hash(const char* s, size_t n) {
  uint64_t h = 1469598103934665603ull;
  for (size_t i = 0; i < n; i++) { h ^= (unsigned char)s[i]; h *= 1099511628211ull; }
  return h;
}

static size_t tab_find_locked(const char* k, size_t n, const char* t, size_t tn) {
  if (g_cap == 0) return 0;
  size_t i = jit_hash(k, n) & (g_cap - 1);
  while (g_tab[i].key) {
    if (g_tab[i].len == n && memcmp(g_tab[i].key, k, n) == 0)
      return (!g_tab[i].text || (g_tab[i].tlen == tn && memcmp(g_tab[i].text, t, tn) == 0)) ? g_tab[i].body : 0;
    i = (i + 1) & (g_cap - 1);
  }
  return 0;
}

static void tab_put_locked(char* k, size_t n, char* t, size_t tn, size_t body) {
  size_t i = jit_hash(k, n) & (g_cap - 1);
  while (g_tab[i].key) {
    if (g_tab[i].len == n && memcmp(g_tab[i].key, k, n) == 0) { free(k); free(t); return; }  /* the first body stays */
    i = (i + 1) & (g_cap - 1);
  }
  g_tab[i] = (jit_entry){k, n, t, tn, body};
  g_n++;
}

/* `Host.Jit.find (key text : @& String) : BaseIO USize`: the body of the key when it was registered (`numlean_jit_register`)
   or its text is `text` (compared byte for byte), `0` when the table has no body of the key or one of another text. */
LEAN_EXPORT size_t numlean_jit_find(b_lean_obj_arg key, b_lean_obj_arg text) {
  pthread_mutex_lock(&g_tab_mu);
  size_t b = tab_find_locked(lean_string_cstr(key), lean_string_size(key) - 1, lean_string_cstr(text),
                             lean_string_size(text) - 1);
  pthread_mutex_unlock(&g_tab_mu);
  return b;
}

static char* dup_string(b_lean_obj_arg s, size_t* n) {
  *n = lean_string_size(s) - 1;
  char* k = malloc(*n + 1);
  if (!k) lean_internal_panic_out_of_memory();
  memcpy(k, lean_string_cstr(s), *n + 1);
  return k;
}

/* The body of the key `k` (of `n` bytes), whose text is `t` (`tn` bytes; NULL: not kept), is `body` from now on; a key that has a
   body keeps it (and its text). Takes `k` and `t`. */
static void tab_add(char* k, size_t n, char* t, size_t tn, size_t body) {
  pthread_mutex_lock(&g_tab_mu);
  if (2 * (g_n + 1) > g_cap) {
    size_t nc = g_cap ? 2 * g_cap : 64;
    jit_entry* old = g_tab;
    size_t oc = g_cap;
    g_tab = calloc(nc, sizeof(jit_entry));
    if (!g_tab) lean_internal_panic_out_of_memory();
    g_cap = nc;
    g_n = 0;
    for (size_t i = 0; i < oc; i++)
      if (old[i].key) tab_put_locked(old[i].key, old[i].len, old[i].text, old[i].tlen, old[i].body);
    free(old);
  }
  tab_put_locked(k, n, t, tn, body);
  pthread_mutex_unlock(&g_tab_mu);
}

/* `Host.Jit.add (key text : @& String) (body : USize) : BaseIO Unit` (unsafe in Lean): the body of the key for the text `text`. */
LEAN_EXPORT lean_obj_res numlean_jit_add(b_lean_obj_arg key, b_lean_obj_arg text, size_t body) {
  size_t n, tn;
  char* k = dup_string(key, &n);
  char* t = dup_string(text, &tn);
  tab_add(k, n, t, tn, body);
  return lean_box(0);
}

/* `Host.Jit.register (key : @& String) (body : USize) : BaseIO Unit` (unsafe in Lean): the body of the key for every text; the key
   is the SHA-256 digest of the one text it stands for (`Host.Jit.registerDigest`). */
LEAN_EXPORT lean_obj_res numlean_jit_register(b_lean_obj_arg key, size_t body) {
  size_t n;
  char* k = dup_string(key, &n);
  tab_add(k, n, NULL, 0, body);
  return lean_box(0);
}

/* `Host.Jit.keyLock (key : @& String) : BaseIO USize`, `Host.Jit.keyUnlock (h : USize) : BaseIO Unit`: the lock of one
   key in the process, so that concurrent first launches of one kernel compile it once and two kernels compile at
   the same time. A mutex per key, made at the first lock of the key and kept for the life of the process (few:
   one per kernel, precision and target resolved). */
typedef struct jit_key_lock {
  char* key;
  size_t len;
  pthread_mutex_t mu;
  struct jit_key_lock* next;
} jit_key_lock;
static jit_key_lock* g_key_locks = NULL;
static pthread_mutex_t g_key_locks_mu = PTHREAD_MUTEX_INITIALIZER;

LEAN_EXPORT size_t numlean_jit_key_lock(b_lean_obj_arg key) {
  const char* k = lean_string_cstr(key);
  size_t n = lean_string_size(key) - 1;
  pthread_mutex_lock(&g_key_locks_mu);
  jit_key_lock* l = g_key_locks;
  while (l && !(l->len == n && memcmp(l->key, k, n) == 0)) l = l->next;
  if (!l) {
    l = calloc(1, sizeof(jit_key_lock));
    char* c = malloc(n + 1);
    if (!l || !c) lean_internal_panic_out_of_memory();
    memcpy(c, k, n + 1);
    l->key = c;
    l->len = n;
    pthread_mutex_init(&l->mu, NULL);
    l->next = g_key_locks;
    g_key_locks = l;
  }
  pthread_mutex_unlock(&g_key_locks_mu);
  pthread_mutex_lock(&l->mu);
  return (size_t)l;
}

LEAN_EXPORT lean_obj_res numlean_jit_key_unlock(size_t h) {
  if (h) pthread_mutex_unlock(&((jit_key_lock*)h)->mu);
  return lean_box(0);
}

/* `Host.Jit.fileLock (path : @& String) : IO USize`, `Host.Jit.fileUnlock (fd : USize) : BaseIO Unit`: an exclusive
   `flock` of the file (created), between processes: two processes that resolve one key on one disk compile it
   once. */
LEAN_EXPORT lean_obj_res numlean_jit_file_lock(b_lean_obj_arg path) {
  int fd = open(lean_string_cstr(path), O_RDWR | O_CREAT | O_CLOEXEC, 0644);
  if (fd < 0)
    return lean_io_result_mk_error(lean_mk_io_user_error(lean_mk_string("NumLean JIT: cannot open the lock file")));
  while (flock(fd, LOCK_EX) != 0) {
    if (errno != EINTR) {
      close(fd);
      return lean_io_result_mk_error(lean_mk_io_user_error(lean_mk_string("NumLean JIT: flock failed")));
    }
  }
  return lean_io_result_mk_ok(lean_box_usize((size_t)fd));
}

LEAN_EXPORT lean_obj_res numlean_jit_file_unlock(size_t fd) {
  flock((int)fd, LOCK_UN);
  close((int)fd);
  return lean_box(0);
}

/* `Host.Jit.count (i : USize) : BaseIO USize`: the kernels this process compiled (0), loaded from the disk (1),
   refused at the load (2). */
static _Atomic size_t g_count[4];
LEAN_EXPORT size_t numlean_jit_count(size_t i) {
  return atomic_load(&g_count[i & 3]);
}
LEAN_EXPORT lean_obj_res numlean_jit_count_add(size_t i) {
  atomic_fetch_add(&g_count[i & 3], 1);
  return lean_box(0);
}

/* `Host.Jit.ccGet : BaseIO String`, `Host.Jit.ccSet (cc : @& String) : BaseIO Unit`: the compiler of the process,
   found once; the first one kept stays. */
static lean_object* g_cc = NULL;
static pthread_mutex_t g_cc_mu = PTHREAD_MUTEX_INITIALIZER;
LEAN_EXPORT lean_obj_res numlean_jit_cc_get(void) {
  pthread_mutex_lock(&g_cc_mu);
  lean_object* c = g_cc;
  pthread_mutex_unlock(&g_cc_mu);
  if (!c) return lean_mk_string("");
  lean_inc(c);
  return c;
}
LEAN_EXPORT lean_obj_res numlean_jit_cc_set(b_lean_obj_arg cc) {
  pthread_mutex_lock(&g_cc_mu);
  if (!g_cc) {
    lean_inc(cc);
    lean_mark_mt(cc);
    lean_mark_persistent(cc);
    g_cc = cc;
  }
  pthread_mutex_unlock(&g_cc_mu);
  return lean_box(0);
}

/* `Host.Jit.createPrivateDir (path : @& String) : BaseIO Unit`: make the directory `path` and those above it that are
   missing, each `0700` from its first moment (whatever the umask); one that exists stays as it is. */
LEAN_EXPORT lean_obj_res numlean_jit_create_private_dir(b_lean_obj_arg path) {
  size_t n = lean_string_size(path) - 1;
  char buf[4096];
  if (n == 0 || n >= sizeof buf) return lean_box(0);
  memcpy(buf, lean_string_cstr(path), n + 1);
  for (size_t i = 1; i <= n; i++) {
    if (buf[i] != '/' && buf[i] != 0) continue;
    char c = buf[i];
    buf[i] = 0;
    mkdir(buf, 0700); /* an error shows in `numlean_jit_dir_private` */
    buf[i] = c;
  }
  return lean_box(0);
}

/* `Host.Jit.dirPrivate (path : @& String) : BaseIO Bool`: `path` is a directory by its own name (absolute, no symbolic
   link and no `..` on the way: what `realpath` gives), and it and every directory above it are owned by the user of the process or by root and are not writable by the group or the
   others, except a sticky directory (`/tmp`) above a directory that the user owns. A library of the cache is opened
   before its text is compared, so the cache is used only in such a directory (`Host.Jit.cacheDir`). */
LEAN_EXPORT uint8_t numlean_jit_dir_private(b_lean_obj_arg path) {
  const char* p0 = lean_string_cstr(path);
  size_t n = strlen(p0);
  if (n == 0 || n >= 4096) return 0;
  char buf[4096];
  memcpy(buf, p0, n + 1);
  uid_t me = geteuid();
  /* the walk below follows the names: through a link it would not see the directories above the target */
  char* real = realpath(buf, NULL);
  int resolved = real && strcmp(real, buf) == 0;
  free(real);
  if (!resolved) return 0;
  struct stat st;
  int childMine = 0;
  for (;;) {
    if (stat(buf, &st) != 0 || !S_ISDIR(st.st_mode)) return 0;
    int ownerOK = st.st_uid == me || st.st_uid == 0;
    int othersWrite = (st.st_mode & (S_IWGRP | S_IWOTH)) != 0;
    if (!ownerOK) return 0;
    if (othersWrite && !((st.st_mode & S_ISVTX) && childMine)) return 0;
    childMine = st.st_uid == me;
    if (strcmp(buf, "/") == 0) return 1;
    char* slash = strrchr(buf, '/');
    if (slash == buf) slash[1] = 0; else *slash = 0;
  }
}

/* ---------------------------------------------------------------------------------------------------------- */
/* Cells: the code of a kernel, by precision                                                                    */
/* ---------------------------------------------------------------------------------------------------------- */

#define JIT_CELL_SLOTS 10
#define CELL_TESTED 8
#define CELL_REBUILT 9

typedef struct {
  /* the entries (0, 1), the mark of a resolution that found no entry (2, 3), by precision; the facts of the kernel
     that a launch reads (4 to 7, `Host.Jit.Prepared.setFacts`); the number of launches that ran with bounds tests
     (8, `Host.Jit.testedLaunches`); the number of launches of a kernel object made for them (9, `Host.Jit.rebuiltLaunches`) */
  _Atomic size_t slot[JIT_CELL_SLOTS];
} jit_cell;

/* `Host.Jit.Cell.testedAdd (c : @& Cell) : BaseIO USize`: count a launch with bounds tests; the count before. */
LEAN_EXPORT size_t numlean_jit_cell_tested_add(b_lean_obj_arg c) {
  jit_cell* p = (jit_cell*)lean_get_external_data(c);
  return atomic_fetch_add_explicit(&p->slot[CELL_TESTED], 1, memory_order_relaxed);
}

/* `Host.Jit.Cell.rebuiltAdd (c : @& Cell) : BaseIO USize`: count a launch whose kernel object is not lasting; the count
   before. */
LEAN_EXPORT size_t numlean_jit_cell_rebuilt_add(b_lean_obj_arg c) {
  jit_cell* p = (jit_cell*)lean_get_external_data(c);
  return atomic_fetch_add_explicit(&p->slot[CELL_REBUILT], 1, memory_order_relaxed);
}

/* An object that outlives the call: a constant, or one that is shared between threads (as every value of the memo is). The
   memo finds it by its address; another object is found by comparing its whole graph. */
static inline int lasting_object(lean_object* o) { return lean_is_scalar(o) || lean_is_persistent(o) || lean_is_mt(o); }

/* `Host.Jit.isLasting (k : @& Kernel) : Bool`. */
LEAN_EXPORT uint8_t numlean_jit_is_lasting(b_lean_obj_arg k) { return lasting_object(k); }

/* The object of the last question for code that was counted on this thread (`Host.Jit.askedSet`); an address, never followed. */
static _Thread_local lean_object* g_asked;

/* `Host.Jit.askedSet (k : @& Kernel) : BaseIO Unit`: not for a lasting object, whose launch counts nothing. */
LEAN_EXPORT lean_obj_res numlean_jit_asked_set(b_lean_obj_arg k) {
  g_asked = lasting_object(k) ? NULL : k;
  return lean_box(0);
}

/* `Host.Jit.askedTake (k : @& Kernel) : BaseIO Bool`: whether the last question was for `k`; it is forgotten. */
LEAN_EXPORT uint8_t numlean_jit_asked_take(b_lean_obj_arg k) {
  int same = g_asked == k;
  g_asked = NULL;
  return same;
}

/* A launch with bounds tests on a fast path (verdict `1`): counted when the kernel has been counted before; `0`, and not
   counted, for its first one, which takes the general way, where Lean registers the kernel and reports it
   (`Host.Jit.Prepared.noteTested`). */
static inline int tested_fast(jit_cell* p) {
  if (atomic_load_explicit(&p->slot[CELL_TESTED], memory_order_relaxed) == 0) return 0;
  atomic_fetch_add_explicit(&p->slot[CELL_TESTED], 1, memory_order_relaxed);
  return 1;
}

static void cell_finalize(void* p) { free(p); }
static void cell_foreach(void* p, b_lean_obj_arg f) { (void)p; (void)f; }
static lean_external_class* g_cell_class = NULL;
static pthread_once_t g_cell_once = PTHREAD_ONCE_INIT;
static void cell_class_init(void) { g_cell_class = lean_register_external_class(cell_finalize, cell_foreach); }

/* `Host.Jit.Cell.new (tag : @& String) (k : @& Kernel) : Cell`: a cell without code (the kernel is not read). */
LEAN_EXPORT lean_obj_res numlean_jit_cell_new(b_lean_obj_arg tag, b_lean_obj_arg k) {
  (void)tag;
  (void)k;
  pthread_once(&g_cell_once, cell_class_init);
  jit_cell* c = calloc(1, sizeof(jit_cell));
  if (!c) lean_internal_panic_out_of_memory();
  return lean_alloc_external(g_cell_class, c);
}

/* `Host.Jit.Cell.set (c : @& Cell) (i code : USize) : BaseIO Unit` (unsafe in Lean). */
LEAN_EXPORT lean_obj_res numlean_jit_cell_set(b_lean_obj_arg c, size_t i, size_t code) {
  jit_cell* p = (jit_cell*)lean_get_external_data(c);
  if (i < JIT_CELL_SLOTS) atomic_store_explicit(&p->slot[i], code, memory_order_release);
  return lean_box(0);
}

/* `Host.Jit.Cell.peek (c : @& Cell) (i : USize) : USize`: the slot `i`, `0` when it was not resolved (the fast path
   of a launch: one load). */
LEAN_EXPORT size_t numlean_jit_cell_peek(b_lean_obj_arg c, size_t i) {
  jit_cell* p = (jit_cell*)lean_get_external_data(c);
  return i < JIT_CELL_SLOTS ? atomic_load_explicit(&p->slot[i], memory_order_acquire) : 0;
}

/* ---------------------------------------------------------------------------------------------------------- */
/* The launch                                                                                                  */
/* ---------------------------------------------------------------------------------------------------------- */

/* The words of the context of a launch before its arguments (`Host.Jit.Entry.ctxHead`): the number of groups, the
   verdict of the test, the entry, the operations of the launch (a guess, for the team). */
enum { CTX_GROUPS = 0, CTX_VERDICT = 1, CTX_ENTRY = 2, CTX_WORK = 3, CTX_HEAD = 4 };

/* The integer `o`, a `Nat` or an `Int` that is not a small one, for an entry: its low 64 bits as `Int64.ofInt` gives
   them, and its magnitude in `*mag`, `2 ^ 64 - 1` (unknown) when it is no `int64_t`. */
static uint64_t numlean_jit_big(b_lean_obj_arg o, uint64_t* mag) {
  int64_t v = lean_int64_of_int(o);
  lean_object* e = lean_int64_to_int(v);
  *mag = lean_int_eq(o, e) ? (v < 0 ? -(uint64_t)v : (uint64_t)v) : ~(uint64_t)0;
  lean_dec(e);
  return (uint64_t)v;
}

/* `Host.Jit.prepare (entry words : USize) (params : @& α) (ins : @& β) (gdims : @& List Nat) (outs : @& γ)
   (small : @& ByteArray) : ByteArray`: the context of a launch, `words` words: the entry reads the tuples of the launch
   and writes the arguments of the body, and its verdict is kept in the context (phase 0 of `Host.Jit.entryPiece`).
   Nothing but the new context is written. */
LEAN_EXPORT lean_obj_res numlean_jit_prepare(size_t entry, size_t words, b_lean_obj_arg params, b_lean_obj_arg ins,
                                             b_lean_obj_arg gdims, b_lean_obj_arg outs, b_lean_obj_arg small) {
  lean_object* ctx = lean_alloc_sarray(1, 8 * words, 8 * words);
  uint64_t* c = (uint64_t*)lean_sarray_cptr(ctx);
  uint64_t a[7] = {(size_t)c, (size_t)params, (size_t)ins, (size_t)gdims, (size_t)outs,
                   (size_t)lean_sarray_cptr(small), (size_t)&numlean_jit_big};
  c[CTX_ENTRY] = entry;
  c[CTX_VERDICT] = ((jit_entry_fn)entry)((size_t)a, 0, 0);
  return ctx;
}

/* **The storage of an output of a launch**: `n` bytes without contents, a `ByteArray` as `lean_alloc_sarray(1, n, n)`
   makes it. From `JIT_STAGGER_MIN` bytes on (mimalloc's arena is on transparent huge pages), the data
   start at an offset modulo 64 KB that cycles over 32 values, 2048 + 256 j bytes. So two such outputs made one after
   the other (fewer than 32 of these allocations apart) never share their offset modulo 64 KB, nor (hence) modulo
   2 MB, and neither does one share it with a large block that mimalloc places as it comes, whose data start 24 bytes
   after a multiple of 64 KB. A stencil whose input and output share that offset loads, on huge pages, about 3x slower
   (Lanyon's Burgers, `docs/design/kernels.md`,
   "Outputs on huge pages"); 64 bytes of difference remove the effect. mimalloc (3.4) takes an offset with an alignment
   of at most 64 KB: above it `mi_malloc_aligned_at` gives `NULL`, so the offset is chosen modulo 64 KB.

   The block is mimalloc's `mi_malloc_aligned_at` (the allocator of Lean's runtime, `LEAN_MIMALLOC`), with the header
   that `lean_alloc_sarray` writes and `m_cs_sz = 0`, as `lean_alloc_object` leaves it for an object that is not small
   (compared with an array that Lean allocates by `Tests/Kernel/Host/OutputOffsets.lean`).
   Trusted: that Lean's runtime frees it as it frees a large scalar array, by `mi_free` (`lean_free_object`), which
   frees a block of `mi_malloc_aligned_at` from the pointer it returned (mimalloc's contract). Without mimalloc, or
   when mimalloc refuses, it is `lean_alloc_sarray`. */
#define JIT_STAGGER_MIN ((size_t)1 << 20)
#define JIT_STAGGER_ALIGN ((size_t)64 << 10)
static atomic_size_t g_stagger;

static lean_object* jit_alloc_bytes(size_t n) {
#ifdef LEAN_MIMALLOC
  if (n >= JIT_STAGGER_MIN && n < SIZE_MAX / 2) {
    size_t j = atomic_fetch_add_explicit(&g_stagger, 1, memory_order_relaxed) % 32;
    size_t head = sizeof(lean_sarray_object);
    size_t d = 2048 + 256 * j;
    /* the block `p` has `p + offset` aligned at 64 KB, so the data `p + head` are at `d` modulo 64 KB */
    lean_sarray_object* o =
        (lean_sarray_object*)mi_malloc_aligned_at(head + n, JIT_STAGGER_ALIGN, JIT_STAGGER_ALIGN + head - d);
    if (o != NULL) {
      lean_inc_heartbeat();
      lean_object* h = (lean_object*)o;
      h->m_cs_sz = 0;
      lean_set_st_header(h, LeanScalarArray, 1);
      o->m_size = n;
      o->m_capacity = n;
      return h;
    }
  }
#endif
  return lean_alloc_sarray(1, n, n);
}

/* `Host.Jit.newBytes (n : USize) : ByteArray`: `n` bytes without contents (`jit_alloc_bytes`). */
LEAN_EXPORT lean_obj_res numlean_jit_new_bytes(size_t n) { return jit_alloc_bytes(n); }

/* `Host.Jit.ctxWord (ctx : @& ByteArray) (i : USize) : USize`: a word of the head of a context. */
LEAN_EXPORT size_t numlean_jit_ctx_word(b_lean_obj_arg ctx, size_t i) {
  return ((const uint64_t*)lean_sarray_cptr(ctx))[i];
}

/* Drop the reference that the buffer `i` of the tuple `ins` holds to its storage `o`, when nobody else sees the
   tuple: so an output that is the storage of that buffer is not copied. The buffer is an `AnyBuf.scalar` or an
   `AnyBuf.array`. */
static void release_storage(lean_object* ins, uint64_t i, lean_object* o) {
  lean_object* t = ins;
  for (;; i--) {
    if (lean_is_scalar(t) || !lean_is_exclusive(t)) return;
    if (i == 0) break;
    t = lean_ctor_get(t, 1);
  }
  lean_object* b = lean_ctor_get(t, 0);
  if (!lean_is_exclusive(b)) return;
  unsigned f = lean_ptr_tag(b) == 0 ? 2 : 4;
  if (lean_ctor_get(b, f) != o) return;
  lean_ctor_set(b, f, lean_box(0));
  lean_dec(o);
}

/* `Host.Jit.finish (ctx : @& ByteArray) (ins : β) (outs : γ) (alias : @& List Nat) (team : USize) : γ`: the run of a launch
   whose verdict is not `0`. `outs` is the tuple of the storages of the outputs, whose contents are the initial ones;
   the output `j` is the storage of the input `alias[j] - 1`, or its own when `alias[j]` is `0` or missing. Every
   storage is made exclusive (the storage itself when nothing else holds it, a copy otherwise), the entry writes the
   addresses (phase 1), and the body runs all groups, on `team` threads. The result is `outs`. `ins` is held until the
   body has run. */
LEAN_EXPORT lean_obj_res numlean_jit_finish(b_lean_obj_arg ctx, lean_obj_arg ins, lean_obj_arg outs,
                                            b_lean_obj_arg alias, size_t team) {
  uint64_t* c = (uint64_t*)lean_sarray_cptr(ctx);
  lean_object** link = &outs;
  for (lean_object* al = alias; !lean_is_scalar(*link); link = &lean_to_ctor(*link)->m_objs[1]) {
    lean_object* t = *link;
    if (!lean_is_exclusive(t)) {
      lean_object* r = lean_alloc_ctor(0, 2, 0);
      for (unsigned f = 0; f < 2; f++) {
        lean_object* x = lean_ctor_get(t, f);
        lean_inc(x);
        lean_ctor_set(r, f, x);
      }
      lean_dec(t);
      *link = t = r;
    }
    lean_object* o = lean_ctor_get(t, 0);
    if (!lean_is_scalar(al)) {
      size_t j = lean_unbox(lean_ctor_get(al, 0));
      if (j != 0) release_storage(ins, j - 1, o);
      al = lean_ctor_get(al, 1);
    }
    lean_ctor_set(t, 0, lean_sarray_ensure_exclusive(o));
  }
  uint64_t a[3] = {(size_t)c, (size_t)outs, (size_t)alias};
  jit_body body = (jit_body)((jit_entry_fn)c[CTX_ENTRY])((size_t)a, 1, 0);
  size_t ng = c[CTX_GROUPS];
  if (team <= 1 || ng <= 1) body((size_t)(c + CTX_HEAD), 0, ng);
  else numlean_par_for(ng, (numlean_par_body)body, (size_t)(c + CTX_HEAD), team);
  lean_dec(ins);
  return outs;
}

/* ---------------------------------------------------------------------------------------------------------- */
/* The launch into one fresh output that it stores entirely                                                     */
/* ---------------------------------------------------------------------------------------------------------- */

/* The prepared kernels of the kernel objects that live as long as the process (the constants of a program), by the address of
   the object: found with a few loads, without a lock and without counting a reference. An entry is never changed or freed, and
   owns its prepared kernel, whose cell the launches that find the entry fill and read. Two kernels that share a slot both
   have an entry, as long as one of the KEPT_PROBES slots from there on is free; a kernel that finds them all taken is launched
   the general way (the memo). */
#define KEPT_SLOTS 4096 /* a power of two */
#define KEPT_PROBES 8
typedef struct {
  lean_object* key;
  lean_object* prepared;
  jit_cell* cell; /* the cell of `prepared` */
} kept_kernel;
static _Atomic(kept_kernel*) g_kept[KEPT_SLOTS];

/* The slot of the object `k` that is tried as the number `i`. */
static inline _Atomic(kept_kernel*)* kept_slot(lean_object* k, size_t i) {
  size_t h = ((uint64_t)(size_t)k * 0x9E3779B97F4A7C15ull) >> 52; /* 12 bits: KEPT_SLOTS */
  return &g_kept[(h + i) & (KEPT_SLOTS - 1)];
}

/* The entry of the object `k`; NULL: none. No entry is ever removed, so an empty slot ends the search. */
static inline kept_kernel* kept_find(lean_object* k) {
  for (size_t i = 0; i < KEPT_PROBES; i++) {
    kept_kernel* e = atomic_load_explicit(kept_slot(k, i), memory_order_acquire);
    if (!e || e->key == k) return e;
  }
  return NULL;
}

/* `Host.Jit.keptPrepared (k : @& Kernel) : Maybe`: the prepared kernel kept for the object `k`, or `box(0)`. */
LEAN_EXPORT lean_obj_res numlean_jit_kept(b_lean_obj_arg k) {
  kept_kernel* e = kept_find(k);
  if (!e) return lean_box(0);
  lean_inc(e->prepared);
  return e->prepared;
}

/* `Host.Jit.keep (k : @& Kernel) (c : Prepared k) (cell : @& Cell) : Prepared k`: keep `c`, whose cell is `cell`, for the object
   `k`, when that lives as long as the process and has a slot. The result is the prepared kernel that is kept (that of another
   thread when it was first), `c` when none is. */
LEAN_EXPORT lean_obj_res numlean_jit_keep(b_lean_obj_arg k, lean_obj_arg c, b_lean_obj_arg cell) {
  if (lean_is_scalar(k) || !lean_is_persistent(k)) return c;
  kept_kernel* e = malloc(sizeof(kept_kernel));
  if (!e) lean_internal_panic_out_of_memory();
  lean_mark_mt(c);
  *e = (kept_kernel){k, c, (jit_cell*)lean_get_external_data(cell)};
  for (size_t i = 0; i < KEPT_PROBES; i++) {
    kept_kernel* other = NULL;
    if (atomic_compare_exchange_strong_explicit(kept_slot(k, i), &other, e, memory_order_acq_rel, memory_order_acquire)) {
      lean_inc(c); /* the entry and the result */
      return c;
    }
    if (other->key == k) {
      free(e);
      lean_dec(c);
      lean_inc(other->prepared);
      return other->prepared;
    }
  }
  free(e);
  return c;
}

/* The flags of a kernel in the slot 5 of its cell (`Host.Jit.flagPre`, `flagSmall`, `flagSet`). */
enum { FLAG_PRE = 1, FLAG_SMALL = 2, FLAG_SET = 4 };
#define ONE_WORDS 64 /* the words of the largest context that is kept on the stack */

/* The tuple of one output, or the list of one number, on the stack, as the entry reads it (`Host.Jit.Entry`): a constructor
   object of two fields, the first one 8 bytes from its start. */
typedef struct {
  lean_object head;
  lean_object* field[2];
} one_output;
_Static_assert(sizeof(lean_object) == 8 && offsetof(one_output, field) == sizeof(lean_object) &&
                   offsetof(one_output, field) == offsetof(lean_ctor_object, m_objs) && sizeof(lean_object*) == 8,
               "the tuple on the stack is laid out as a constructor object");

/* `Host.Jit.launchOne (k : @& Kernel) (slot : USize) (proved : Bool) (params : @& α) (ins : @& β) (gdims : @& List Nat)
   (m : @& Nat) : Maybe`: the launch of the kept kernel of the object `k` into one fresh output of `m` scalars without contents,
   on the calling thread; the storage of the output, or `box(0)` when this launch is for the general way
   (`numlean_jit_prepare`, `numlean_jit_finish`), and then nothing has run: no prepared kernel is kept for `k`, its cell is not
   complete, the kernel has a precondition without a proof, a parameter that is a small array or a context of more than
   ONE_WORDS words, the output has `2 ^ 60` scalars or more, the launch is worth a team, or the entry refuses it. The last two are
   known from the entry, after the output is allocated: such a launch allocates twice and runs the test twice, little beside
   the work of a team or of the interpreter. The phases and the verdict of the entry are those of the general way; the
   context and the tuple of the output are on the stack. */
LEAN_EXPORT lean_obj_res numlean_jit_launch_one(b_lean_obj_arg k, size_t slot, uint8_t proved, b_lean_obj_arg params,
                                                b_lean_obj_arg ins, b_lean_obj_arg gdims, b_lean_obj_arg m) {
  kept_kernel* kept = kept_find(k);
  if (!kept || slot > 1 || !lean_is_scalar(m)) return lean_box(0);
  jit_cell* p = kept->cell;
  size_t fl = atomic_load_explicit(&p->slot[5], memory_order_acquire);
  size_t entry = atomic_load_explicit(&p->slot[slot], memory_order_acquire);
  size_t words = atomic_load_explicit(&p->slot[4], memory_order_relaxed);
  size_t n = lean_unbox(m);
  if (!(fl & FLAG_SET) || (fl & FLAG_SMALL) || ((fl & FLAG_PRE) && !proved) || entry == 0 || words > ONE_WORDS || n >> 60)
    return lean_box(0);
  n *= slot == 0 ? 4 : 8;
  lean_object* o = jit_alloc_bytes(n);
  one_output outs = {{.m_rc = 1, .m_cs_sz = 0, .m_other = 2, .m_tag = 0}, {o, lean_box(0)}};
  uint64_t c[ONE_WORDS];
  uint64_t a[7] = {(size_t)c, (size_t)params, (size_t)ins, (size_t)gdims, (size_t)&outs, 0, (size_t)&numlean_jit_big};
  c[CTX_VERDICT] = ((jit_entry_fn)entry)((size_t)a, 0, 0);
  size_t ng = c[CTX_GROUPS];
  if (c[CTX_VERDICT] == 0 || c[CTX_WORK] >= atomic_load_explicit(&p->slot[6 + slot], memory_order_relaxed) ||
      (c[CTX_VERDICT] == 1 && !tested_fast(p))) {
    lean_dec(o);
    return lean_box(0);
  }
  uint64_t b[3] = {(size_t)c, (size_t)&outs, (size_t)lean_box(0)};
  ((jit_body)((jit_entry_fn)entry)((size_t)b, 1, 0))((size_t)(c + CTX_HEAD), 0, ng);
  return o;
}

/* ---------------------------------------------------------------------------------------------------------- */
/* The launch whose one output is the storage of an input                                                       */
/* ---------------------------------------------------------------------------------------------------------- */

/* `Host.Jit.launchOneIn (k : @& Kernel) (slot : USize) (proved : Bool) (params : @& α) (ins : β) (gdims : @& List Nat)
   (j : USize) (small : @& ByteArray) : Stored`: the launch of the kept kernel of the object `k` whose one output is the storage
   of the input `j`, on the calling thread. The result is the storage, updated in place (a copy, when someone else holds it), or `ins` itself,
   unchanged, when this launch is for the general way; and then nothing has run. The cases are those of `numlean_jit_launch_one`.
   A kernel with small arrays among its parameters is launched when `small` has their words (those of `numlean_jit_prepare`).
   The phases and the verdict of the entry are those of the general way, and so is the order: the test reads the inputs
   before anything is taken out of them. `ins` is held until the body has run. */
LEAN_EXPORT lean_obj_res numlean_jit_launch_one_in(b_lean_obj_arg k, size_t slot, uint8_t proved, b_lean_obj_arg params,
                                                   lean_obj_arg ins, b_lean_obj_arg gdims, size_t j, b_lean_obj_arg small) {
  kept_kernel* kept = kept_find(k);
  if (!kept || slot > 1) return ins;
  jit_cell* p = kept->cell;
  size_t fl = atomic_load_explicit(&p->slot[5], memory_order_acquire);
  size_t entry = atomic_load_explicit(&p->slot[slot], memory_order_acquire);
  size_t words = atomic_load_explicit(&p->slot[4], memory_order_relaxed);
  if (!(fl & FLAG_SET) || ((fl & FLAG_SMALL) && lean_sarray_size(small) == 0) || ((fl & FLAG_PRE) && !proved) || entry == 0 ||
      words > ONE_WORDS)
    return ins;
  lean_object* t = ins;
  for (size_t i = 0; i < j && !lean_is_scalar(t); i++) t = lean_ctor_get(t, 1);
  if (lean_is_scalar(t)) return ins;
  /* the buffer, an `AnyBuf.scalar` or an `AnyBuf.array`, as in `release_storage` */
  lean_object* b = lean_ctor_get(t, 0);
  lean_object* o = lean_ctor_get(b, lean_ptr_tag(b) == 0 ? 2 : 4);
  one_output outs = {{.m_rc = 1, .m_cs_sz = 0, .m_other = 2, .m_tag = 0}, {o, lean_box(0)}};
  one_output alias = {{.m_rc = 1, .m_cs_sz = 0, .m_other = 2, .m_tag = 1}, {lean_box(j + 1), lean_box(0)}};
  uint64_t c[ONE_WORDS];
  uint64_t a[7] = {(size_t)c, (size_t)params, (size_t)ins, (size_t)gdims, (size_t)&outs, (size_t)lean_sarray_cptr(small),
                   (size_t)&numlean_jit_big};
  c[CTX_VERDICT] = ((jit_entry_fn)entry)((size_t)a, 0, 0);
  size_t ng = c[CTX_GROUPS];
  if (c[CTX_VERDICT] == 0 || c[CTX_WORK] >= atomic_load_explicit(&p->slot[6 + slot], memory_order_relaxed) ||
      (c[CTX_VERDICT] == 1 && !tested_fast(p)))
    return ins;
  lean_inc(o);
  release_storage(ins, j, o);
  o = lean_sarray_ensure_exclusive(o);
  outs.field[0] = o;
  uint64_t d[3] = {(size_t)c, (size_t)&outs, (size_t)&alias};
  ((jit_body)((jit_entry_fn)entry)((size_t)d, 1, 0))((size_t)(c + CTX_HEAD), 0, ng);
  lean_dec(ins);
  return o;
}

/* ---------------------------------------------------------------------------------------------------------- */
/* The launch on operands                                                                                      */
/* ---------------------------------------------------------------------------------------------------------- */

enum { OPERAND_INTS = 8, OPERAND_BUFS = 3 }; /* `Host.Jit.Entry.maxInts`, `maxBufs` */

/* `Host.Jit.launchOn`: the launch of the kept kernel of the object `k` on the operands of `KernelOps.launchOperands`
   (`Run/Operands.lean`), on the calling thread, by the phase 2 of its entry (`Host.Jit.Entry.operands`), which takes them as words.
   `bits` are those of the real. The result is the storage of `y`, updated in place (a copy, when someone else holds it), or the
   pair `(y, ())` when this launch is for the general way, and then nothing has run: the cases of `numlean_jit_launch_one`, a size
   that is no machine word, and a kernel that has no such phase. `y` is made exclusive before the test, so that its address is
   known: a copy that the test then refuses has the same contents. Everything but `y` is borrowed, so it lives until the body has
   run. */
LEAN_EXPORT lean_obj_res numlean_jit_launch_on(b_lean_obj_arg k, size_t slot, uint8_t own, uint64_t bits, b_lean_obj_arg i0,
                                               b_lean_obj_arg i1, b_lean_obj_arg i2, b_lean_obj_arg i3, b_lean_obj_arg i4,
                                               b_lean_obj_arg i5, b_lean_obj_arg i6, b_lean_obj_arg i7, b_lean_obj_arg m,
                                               lean_obj_arg y, b_lean_obj_arg n, b_lean_obj_arg x, b_lean_obj_arg p,
                                               b_lean_obj_arg z, uint8_t axis, b_lean_obj_arg e) {
  /* The words of the operands go to their place before anything else. A launch of a thousand entries ends with more stores than the
     CPU has written yet, and every store of the next launch waits behind them (10 ns in all): no operand is put aside first. */
  uint64_t a[6 + OPERAND_INTS + 2 * OPERAND_BUFS + 2]; /* 5 .. : the real, the integers, the buffers (as many as the kernel has) */
  a[5] = bits;
  a[6] = (size_t)i0, a[7] = (size_t)i1, a[8] = (size_t)i2, a[9] = (size_t)i3;
  a[10] = (size_t)i4, a[11] = (size_t)i5, a[12] = (size_t)i6, a[13] = (size_t)i7;
  kept_kernel* kept = kept_find(k);
  if (!kept || slot > 1 || !lean_is_scalar(m) || !lean_is_scalar(n) || !lean_is_scalar(p) || !lean_is_scalar(e)) goto general;
  jit_cell* cell = kept->cell;
  size_t fl = atomic_load_explicit(&cell->slot[5], memory_order_acquire);
  size_t entry = atomic_load_explicit(&cell->slot[slot], memory_order_acquire);
  size_t words = atomic_load_explicit(&cell->slot[4], memory_order_relaxed);
  size_t ng = axis ? lean_unbox(e) : 1;
  if (!(fl & FLAG_SET) || (fl & (FLAG_SMALL | FLAG_PRE)) || entry == 0 || words > ONE_WORDS)
    goto general;
  y = lean_sarray_ensure_exclusive(y);
  uint64_t c[ONE_WORDS];
  a[0] = (size_t)c, a[1] = (size_t)&numlean_jit_big, a[2] = (size_t)y, a[3] = axis, a[4] = ng;
  uint64_t* b = a + 6 + OPERAND_INTS;
  if (own) {
    b[0] = lean_unbox(m);
    b[1] = (size_t)y;
    b += 2;
  }
  b[0] = lean_unbox(n);
  b[1] = (size_t)x;
  b[2] = lean_unbox(p);
  b[3] = (size_t)z;
  jit_body body = (jit_body)((jit_entry_fn)entry)((size_t)a, 2, 0);
  if (!body || c[CTX_WORK] >= atomic_load_explicit(&cell->slot[6 + slot], memory_order_relaxed) ||
      (c[CTX_VERDICT] == 1 && !tested_fast(cell)))
    goto general;
  body((size_t)(c + CTX_HEAD), 0, ng);
  return y;
general:;
  lean_object* r = lean_alloc_ctor(0, 2, 0);
  lean_ctor_set(r, 0, y);
  lean_ctor_set(r, 1, lean_box(0));
  return r;
}

/* ---------------------------------------------------------------------------------------------------------- */
/* A memo of pure functions of an object (`memoForImpl`): what the JIT computes once per kernel object            */
/* (the port of `numleanopencl_memo` of NumLeanOpenCL)                                                          */
/* ---------------------------------------------------------------------------------------------------------- */

// Two tables. An entry of the first is found by the address of the key object and a tag; the table holds a
// reference to the key, so that its address is never another object's while the entry is there. An entry of the
// second is found by the *structure* of the key (a hash of the whole object graph, then a comparison of the whole
// graphs): a key that is built again for every call (a kernel made from another kernel object by a function) is
// found there. A key whose graph is too large to walk, or that contains an object that cannot be compared by its
// contents (a thunk, a task, a reference, an external object), is in the first table only.
//
// Entries of one bucket are chained: **two keys do not evict each other because they share a bucket**. (The hash of a key
// with closures has the addresses of their code, so which keys meet changes with every process; with one entry per slot two
// kernels of a program would in some processes be prepared again at every launch.) A table holds at most MEMO_CAP
// entries, so that keys made for every call cannot fill the memory; beyond them the oldest entry goes.
#define MEMO_BUCKETS 4096   // a power of two
#define MEMO_CAP 16384
#define MEMO_ALIKE 8        // entries of one structural hash (64 bits) that a lookup compares, the newest first
#define MEMO_BUDGET 200000  // objects visited by one hash or one comparison
#define MEMO_DEPTH 20000    // nesting of one hash or one comparison
typedef struct {
    lean_object* key;  // owned; NULL: empty
    uint64_t tag;
    uint64_t hash;     // of the structure, or the address
    lean_object* val;  // owned
    uint32_t next;     // the next entry of the bucket, plus one; 0: the last
} memo_entry;
typedef struct {
    memo_entry e[MEMO_CAP];
    uint32_t head[MEMO_BUCKETS];  // the first entry of the bucket, plus one; 0: none
    size_t puts;                  // entries made so far: the next goes to puts % MEMO_CAP
} memo_table;
static memo_table g_jmemo;   // by address
static memo_table g_jsmemo;  // by structure
static pthread_mutex_t g_jmemo_mutex = PTHREAD_MUTEX_INITIALIZER;

static inline uint64_t mix64(uint64_t h, uint64_t x) {
    h ^= x + 0x9E3779B97F4A7C15ull + (h << 6) + (h >> 2);
    return h * 0xD6E8FEB86659FD93ull;
}

static uint64_t hash_bytes(uint64_t h, const uint8_t* p, size_t n) {
    for (size_t i = 0; i < n; i++) h = (h ^ p[i]) * 0x100000001B3ull;
    return h;
}

// The structural hash of an object graph: 0 on failure (too large, too deep, or an object without contents to
// compare), else 1 with the hash in `*out`. Objects that are equal by `deep_eq` have the same hash.
static int deep_hash(lean_object* o, uint64_t* out, long* budget, int depth) {
    if (lean_is_scalar(o)) {
        *out = mix64(0x51, (uint64_t)(size_t)o);
        return 1;
    }
    if (--*budget < 0 || depth > MEMO_DEPTH) return 0;
    unsigned tag = lean_ptr_tag(o);
    uint64_t h = mix64(0x7A, tag), c;
    if (tag <= LeanMaxCtorTag) {
        unsigned n = lean_ctor_num_objs(o);
        size_t sz = lean_object_byte_size(o), head = sizeof(lean_ctor_object) + n * sizeof(void*);
        if (sz < head) return 0;
        h = mix64(h, n);
        h = hash_bytes(h, (const uint8_t*)o + head, sz - head);
        for (unsigned i = 0; i < n; i++) {
            if (!deep_hash(lean_ctor_get(o, i), &c, budget, depth + 1)) return 0;
            h = mix64(h, c);
        }
    } else if (tag == LeanClosure) {
        unsigned n = lean_closure_num_fixed(o);
        h = mix64(mix64(mix64(h, (uint64_t)(size_t)lean_closure_fun(o)), lean_closure_arity(o)), n);
        for (unsigned i = 0; i < n; i++) {
            if (!deep_hash(lean_closure_get(o, i), &c, budget, depth + 1)) return 0;
            h = mix64(h, c);
        }
    } else if (tag == LeanArray) {
        size_t n = lean_array_size(o);
        h = mix64(h, n);
        for (size_t i = 0; i < n; i++) {
            if (!deep_hash(lean_array_get_core(o, i), &c, budget, depth + 1)) return 0;
            h = mix64(h, c);
        }
    } else if (tag == LeanScalarArray) {
        size_t n = lean_sarray_size(o) * lean_sarray_elem_size(o);
        h = hash_bytes(mix64(h, n), lean_sarray_cptr(o), n);
    } else if (tag == LeanString) {
        h = hash_bytes(mix64(h, lean_string_size(o)), (const uint8_t*)lean_string_cstr(o), lean_string_size(o));
    } else if (tag == LeanMPZ) {
        // by the value: its low 64 bits, and its remainders by two primes below 2^31 (numbers that differ by a multiple
        // of 2^64). The remainder of a number that is not small by one below 2^31 is small.
        h = mix64(h, (uint64_t)lean_int64_of_int(o));
        static const int64_t primes[2] = {2147483647, 2147483629};
        for (int i = 0; i < 2; i++) {
            lean_object* r = lean_int_emod(o, lean_int64_to_int(primes[i]));
            h = mix64(h, (uint64_t)(size_t)r);
        }
    } else {
        return 0;
    }
    *out = h;
    return 1;
}

// The two object graphs are the same: the same constructors with the same scalars, the same closures (the same
// code and the same captured values), the same arrays, strings and numbers. 0 also when that cannot be decided
// (too large, too deep, an object without contents to compare).
static int deep_eq(lean_object* a, lean_object* b, long* budget, int depth) {
    if (a == b) return 1;
    if (lean_is_scalar(a) || lean_is_scalar(b)) return 0;
    if (--*budget < 0 || depth > MEMO_DEPTH) return 0;
    unsigned tag = lean_ptr_tag(a);
    if (tag != lean_ptr_tag(b)) return 0;
    if (tag <= LeanMaxCtorTag) {
        unsigned n = lean_ctor_num_objs(a);
        size_t sz = lean_object_byte_size(a), head = sizeof(lean_ctor_object) + n * sizeof(void*);
        if (n != lean_ctor_num_objs(b) || sz != lean_object_byte_size(b) || sz < head) return 0;
        if (memcmp((const uint8_t*)a + head, (const uint8_t*)b + head, sz - head) != 0) return 0;
        for (unsigned i = 0; i < n; i++)
            if (!deep_eq(lean_ctor_get(a, i), lean_ctor_get(b, i), budget, depth + 1)) return 0;
        return 1;
    }
    if (tag == LeanClosure) {
        unsigned n = lean_closure_num_fixed(a);
        if (lean_closure_fun(a) != lean_closure_fun(b) || lean_closure_arity(a) != lean_closure_arity(b) ||
            n != lean_closure_num_fixed(b))
            return 0;
        for (unsigned i = 0; i < n; i++)
            if (!deep_eq(lean_closure_get(a, i), lean_closure_get(b, i), budget, depth + 1)) return 0;
        return 1;
    }
    if (tag == LeanArray) {
        size_t n = lean_array_size(a);
        if (n != lean_array_size(b)) return 0;
        for (size_t i = 0; i < n; i++)
            if (!deep_eq(lean_array_get_core(a, i), lean_array_get_core(b, i), budget, depth + 1)) return 0;
        return 1;
    }
    if (tag == LeanScalarArray) {
        size_t n = lean_sarray_size(a);
        return lean_sarray_elem_size(a) == lean_sarray_elem_size(b) && n == lean_sarray_size(b) &&
               memcmp(lean_sarray_cptr(a), lean_sarray_cptr(b), n * lean_sarray_elem_size(a)) == 0;
    }
    if (tag == LeanString)
        return lean_string_size(a) == lean_string_size(b) &&
               memcmp(lean_string_cstr(a), lean_string_cstr(b), lean_string_size(a)) == 0;
    if (tag == LeanMPZ) return lean_int_big_eq(a, b);
    return 0;
}

static inline uint32_t* memo_bucket(memo_table* t, uint64_t tag, uint64_t hash) {
    return &t->head[mix64(hash, tag) >> 52];  // 12 bits: MEMO_BUCKETS
}

// The entry of the key object `key` under the tag, by its address; NULL: none. Under the lock.
static memo_entry* memo_at(lean_object* key, uint64_t tag) {
    for (uint32_t i = *memo_bucket(&g_jmemo, tag, (uint64_t)(size_t)key); i; i = g_jmemo.e[i - 1].next) {
        memo_entry* e = &g_jmemo.e[i - 1];
        if (e->key == key && e->tag == tag) return e;
    }
    return NULL;
}

// Puts (key, tag, hash, val) into a table (references are taken here). An object that is in the table by its address
// gets the new value; otherwise the entry is a new one, and the oldest one goes when the table is full.
static void memo_put(memo_table* t, lean_object* key, uint64_t tag, uint64_t hash, lean_object* val) {
    lean_mark_mt(key);
    lean_inc(key);
    if (!lean_is_scalar(val)) {
        lean_mark_mt(val);
        lean_inc(val);
    }
    lean_object *old_key = NULL, *old_val = NULL;
    pthread_mutex_lock(&g_jmemo_mutex);
    memo_entry* e = t == &g_jmemo ? memo_at(key, tag) : NULL;
    if (e) {
        old_key = e->key;
        old_val = e->val;
        e->val = val;
    } else {
        uint32_t i = (uint32_t)(t->puts++ % MEMO_CAP);
        e = &t->e[i];
        if (e->key) {
            uint32_t* p = memo_bucket(t, e->tag, e->hash);
            while (*p != i + 1) p = &t->e[*p - 1].next;
            *p = e->next;
            old_key = e->key;
            old_val = e->val;
        }
        uint32_t* head = memo_bucket(t, tag, hash);
        *e = (memo_entry){key, tag, hash, val, *head};
        *head = i + 1;
    }
    pthread_mutex_unlock(&g_jmemo_mutex);
    if (old_key) {
        lean_dec(old_key);
        if (!lean_is_scalar(old_val)) lean_dec(old_val);
    }
}

static inline void memo_put_addr(lean_object* key, uint64_t tag, lean_object* val) {
    memo_put(&g_jmemo, key, tag, (uint64_t)(size_t)key, val);
}

// `memoName (k : Kernel) (name : @& String) : Kernel`: `k`, with `name` as the value of the object under the tag 2
// (found by the address of the object, while the entry stays).
LEAN_EXPORT lean_obj_res numlean_jit_memo_name(lean_obj_arg k, b_lean_obj_arg name) {
    if (!lean_is_scalar(k)) memo_put_addr(k, 2, name);
    return k;
}

// `memoForImpl (key : @& α) (tag : UInt64) (make : α → β) : β`: `make key`, computed once per (key, tag) while the
// entry stays in a table: the key is found by its address, or else by its structure.
LEAN_EXPORT lean_obj_res numlean_jit_memo(b_lean_obj_arg key, uint64_t tag, lean_obj_arg make) {
    if (lean_is_scalar(key)) return lean_apply_1(make, key);
    pthread_mutex_lock(&g_jmemo_mutex);
    memo_entry* at = memo_at(key, tag);
    if (at) {
        lean_object* v = at->val;
        lean_inc(v);
        pthread_mutex_unlock(&g_jmemo_mutex);
        lean_dec(make);
        return v;
    }
    pthread_mutex_unlock(&g_jmemo_mutex);
    // an object that outlives the call (a constant, or one that is shared between threads) is worth an entry by
    // its address; an object made for this call is not
    int lasting = lasting_object(key);
    uint64_t h = 0;
    long budget = MEMO_BUDGET;
    int structural = deep_hash(key, &h, &budget, 0);
    if (structural) {
        // the entries of the hash, compared outside the lock
        lean_object *ck[MEMO_ALIKE], *cv[MEMO_ALIKE], *found = NULL;
        int n = 0;
        pthread_mutex_lock(&g_jmemo_mutex);
        for (uint32_t i = *memo_bucket(&g_jsmemo, tag, h); i && n < MEMO_ALIKE; i = g_jsmemo.e[i - 1].next) {
            memo_entry* e = &g_jsmemo.e[i - 1];
            if (e->hash != h || e->tag != tag) continue;
            ck[n] = e->key;
            cv[n] = e->val;
            lean_inc(ck[n]);
            lean_inc(cv[n]);
            n++;
        }
        pthread_mutex_unlock(&g_jmemo_mutex);
        for (int i = 0; i < n; i++) {
            budget = MEMO_BUDGET;
            if (!found && deep_eq(ck[i], key, &budget, 0)) found = cv[i];
            else lean_dec(cv[i]);
            lean_dec(ck[i]);
        }
        if (found) {
            if (lasting) memo_put_addr(key, tag, found);
            lean_dec(make);
            return found;
        }
    }
    lean_inc(key);
    lean_object* v = lean_apply_1(make, key);
    if (structural) memo_put(&g_jsmemo, key, tag, h, v);
    if (lasting || !structural) memo_put_addr(key, tag, v);
    return v;
}

// `memoForgets (k : @& Kernel) : BaseIO Bool`: another object of the structure of `k` may not be found: the graph cannot be
// compared, or the table of structures has dropped entries.
LEAN_EXPORT uint8_t numlean_jit_memo_forgets(b_lean_obj_arg k) {
    pthread_mutex_lock(&g_jmemo_mutex);
    int full = g_jsmemo.puts > MEMO_CAP;
    pthread_mutex_unlock(&g_jmemo_mutex);
    uint64_t h;
    long budget = MEMO_BUDGET;
    return full || !deep_hash(k, &h, &budget, 0);
}

