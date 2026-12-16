#include <cstdlib>

#include <executorch/extension/memory_allocator/cpu_caching_malloc_allocator.h>
#include <executorch/extension/memory_allocator/memory_allocator_utils.h>

namespace executorch::extension {

CPUCachingAllocator::CPUCachingAllocator(uint32_t max_size)
    : MemoryAllocator(0, nullptr) {
  max_size_ = max_size;
  current_size_ = 0;
}

void* CPUCachingAllocator::allocate(size_t size, size_t alignment) {
  EXECUTORCH_TRACK_ALLOCATION(prof_id(), size);

  if (!isPowerOf2(alignment)) {
    ET_LOG(Error, "Alignment %zu is not a power of 2", alignment);
    return nullptr;
  }
  alignment = std::max(alignment, kCachingAllocatorDefaultAlignment);
  auto adjusted_size_value =
      executorch::extension::utils::get_aligned_size(size, alignment);
  if (!adjusted_size_value.ok() ||
      adjusted_size_value.get() > SIZE_MAX - sizeof(void*)) {
    return nullptr;
  }
  size = adjusted_size_value.get();

  std::lock_guard<std::mutex> guard(mutex_);
  auto it = available_map_.find(size);
  if (it != available_map_.end()) {
    Blocks& blocks = it->second;
    if (blocks.round != round_) {
      blocks.next = blocks.head;
      blocks.round = round_;
    }
    if (blocks.next != nullptr) {
      void** block = static_cast<void**>(blocks.next);
      blocks.next = *block;
      return alignPointer(block + 1, alignment);
    }
  }
  // malloc first, so a failed malloc returns nullptr before any bookkeeping.
  // The block keeps the link to the next block of its size in front of the
  // user memory.
  void** block = static_cast<void**>(std::malloc(sizeof(void*) + size));
  if (block == nullptr) {
    ET_LOG(Error, "Failed to allocate memory");
    return nullptr;
  }
  Blocks& blocks = available_map_[size];
  *block = blocks.head;
  blocks.head = block;
  blocks.round = round_;
  current_size_ += size;
  return alignPointer(block + 1, alignment);
}

void CPUCachingAllocator::free_everything() {
  // We dont lock mutex_ here because it will cause deadlock otherwise
  // we could use recursive_mutex but we just design this differently since
  // free_cache is not a public API anyways
  for (const auto& it : available_map_) {
    void* block = it.second.head;
    while (block != nullptr) {
      void* next = *static_cast<void**>(block);
      std::free(block);
      block = next;
    }
  }
  available_map_.clear();
  current_size_ = 0;
}

void CPUCachingAllocator::reset() {
  std::lock_guard<std::mutex> guard(mutex_);
  // Past max_size_, free everything. Otherwise a new round hands every block
  // back at once, and each size rewinds on its next allocate().
  if (current_size_ > max_size_) {
    free_everything();
  } else {
    ++round_;
  }
}

CPUCachingAllocator::~CPUCachingAllocator() {
  // destructor must be called in thread safe manner
  reset();
  free_everything();
}

} // namespace executorch::extension
