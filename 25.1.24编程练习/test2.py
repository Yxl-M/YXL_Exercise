# def bubble_sort(nums):
#     """使用冒泡排序将列表从小到大排序。"""
#     n = len(nums)

#     for i in range(n - 1):
#         swapped = False

#         for j in range(n - 1 - i):
#             if nums[j] > nums[j + 1]:
#                 nums[j], nums[j + 1] = nums[j + 1], nums[j]
#                 swapped = True

#         if not swapped:
#             break

#     return nums


# numbers = [64, 34, 25, 12, 22, 11, 90]
# print("排序前:", numbers)
# print("排序后:", bubble_sort(numbers))

def quick_sort(arr):
    """使用快速排序将列表从小到大排序。"""
    if len(arr) <= 1:
        return arr
    else:
        pivot = arr[len(arr) // 2]
        left = [x for x in arr if x < pivot]
        middle = [x for x in arr if x == pivot]
        right = [x for x in arr if x > pivot]
        return quick_sort(left) + middle + quick_sort(right)
numbers = [64, 34, 25, 12, 22, 11, 90]
print("排序前:", numbers)
print("排序后:", quick_sort(numbers))   

def bubble_sort(nums):

  """使用冒泡排序将列表从小到大排序。"""
  n = len(nums)                                               
  for i in range(n - 1):
        swapped = False

        for j in range(n - 1 - i):
            if nums[j] > nums[j + 1]:
                nums[j], nums[j + 1] = nums[j + 1], nums[j]
                swapped = True

        if not swapped:
            break
  return nums                                 

numbers = [64, 34, 25, 12, 22, 11, 90]
print("排序前:", numbers)
print("排序后:", bubble_sort(numbers))          

