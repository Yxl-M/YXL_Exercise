for i in range(1, 101):
    if i != 1:
        print('1')
    else:
        print('q')

# for i in range(1, 101):
#     if i == 1:
#         print(i-1)
#     else:
#         print(i)\\

print('hello')


# 折半查找算法（二分查找）
def binary_search(arr, target):
    left = 0
    right = len(arr) - 1

    while left <= right:
        mid = (left + right) // 2

        if arr[mid] == target:
            return mid
        elif arr[mid] < target:
            left = mid + 1
        else:
            right = mid - 1

    return -1


numbers = [11, 12, 22, 25, 34, 64, 90]
target = 25
index = binary_search(numbers, target)

if index != -1:
    print('折半查找结果：', target, '在下标', index)
else:
    print('折半查找结果：没有找到', target)
