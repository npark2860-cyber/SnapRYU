#pragma once
#include <stdint.h>
#include <vulkan/vulkan.h>
uint64_t astra_image_begin(VkDevice,const void*,VkImage,uint64_t,uint32_t,uint32_t);
void astra_image_attempt_begin(uint64_t,uint32_t);
void astra_image_attempt_end(VkDeviceMemory);
void astra_image_reclaim(unsigned,uint64_t,uint64_t);
void astra_image_end(uint64_t,int);
