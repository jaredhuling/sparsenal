// System calls behind inst/include/alloc_release.h. This file
// includes no R header: the macOS Mach headers define TRUE and FALSE as
// macros, which break R's Rboolean in the same translation unit.
#include "alloc_release.h"

#if defined(__APPLE__)
#include <malloc/malloc.h>
#include <mach/mach.h>
#endif

namespace sparsenal {
namespace alloc_os {

long long cached_excess_bytes() {
#if defined(__APPLE__)
  task_vm_info_data_t info;
  mach_msg_type_number_t count = TASK_VM_INFO_COUNT;
  if (task_info(mach_task_self(), TASK_VM_INFO,
                reinterpret_cast<task_info_t>(&info), &count) != KERN_SUCCESS)
    return -1;
  const long long resident = static_cast<long long>(info.resident_size);
  const long long footprint = static_cast<long long>(info.phys_footprint);
  return resident > footprint ? resident - footprint : 0;
#else
  return -1;
#endif
}

void release_cache() {
#if defined(__APPLE__)
  malloc_zone_pressure_relief(nullptr, 0);
#endif
}

}  // namespace alloc_os
}  // namespace sparsenal
