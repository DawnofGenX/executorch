#pragma once

#include <cstddef>
#include <mutex>

#include <executorch/runtime/core/memory_allocator.h>

#ifdef USE_C10_FLAT_HASH_MAP
#include <c10/util/flat_hash_map.h>
#else
#include <unordered_map>
#endif

/*
 * CPUCachingAllocator:
 * This file is copied over from c10/mobile/CPUCachingAllocator.h
 * It is a thread safe caching allocator.
 */

namespace executorch::extension {

#ifdef USE_C10_FLAT_HASH_MAP
template <typename KeyType, typename ValueType>
using FlatHashMap = ska::flat_hash_map<KeyType, ValueType>;
#else
template <typename KeyType, typename ValueType>
using FlatHashMap = std::unordered_map<KeyType, ValueType>;
#endif

constexpr size_t kCachingAllocatorDefaultAlignment = 64;
class CPUCachingAllocator : public executorch::runtime::MemoryAllocator {
  /*
   * What it does:
   * Caches all the allocations carried out by this allocator.
   * Cache key is the size of the allocation.
   * If requested size is found in the cache returns the cached pointer.
   * What it does not do:
   * No speculative allocation for any future allocations.
   */
 private:
  void free_everything();

 protected:
  // All blocks of one size, linked through a pointer at the start of each
  // block. reset() returns every handed out block at once, so the blocks from
  // head up to next are handed out. An entry from an older round has no block
  // handed out, so a reset() that keeps the cache only advances round_.
  struct Blocks {
    void* head = nullptr;
    void* next = nullptr;
    uint64_t round = 0;
  };
  FlatHashMap<size_t, Blocks> available_map_;
  uint64_t round_ = 1;
  // Since available_map_ and other member variables are mutated/read via
  // all public APIs, we need a mutex to protect concurrent access to these
  // instance members.
  std::mutex mutex_;
  size_t max_size_;
  size_t current_size_;

 public:
  /*
    max_size: Maximum size of memory to cache. Never cache more than that.
  */
  explicit CPUCachingAllocator(uint32_t max_size);
  // No copies allowed
  CPUCachingAllocator(const CPUCachingAllocator&) = delete;
  CPUCachingAllocator& operator=(const CPUCachingAllocator&) = delete;
  // No moves allowed
  CPUCachingAllocator(CPUCachingAllocator&&) = delete;
  CPUCachingAllocator& operator=(CPUCachingAllocator&&) = delete;
  // Checks the cache to see if allocation of size bytes can be found.
  // If so return cached memory, else
  // allocates memory, records it for caching and returns.
  void* allocate(
      size_t size,
      size_t alignment = kCachingAllocatorDefaultAlignment) override;
  void reset() override;
  ~CPUCachingAllocator();
};

} // namespace executorch::extension
