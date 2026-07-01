import cv2
import glob

# 图片路径
images_path = "opencv_calib/calib_*.jpg"
images = glob.glob(images_path)

if not images:
    print("没有找到图片，请检查路径。")
    exit()

# 读取第一张图片
img = cv2.imread(images[0])
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

# 尝试不同的内角点数（列数, 行数）
for cols in range(7, 12):   # 列数 7~11
    for rows in range(5, 9): # 行数 5~8
        pattern = (cols, rows)
        ret, corners = cv2.findChessboardCorners(gray, pattern, None)
        if ret:
            print(f"匹配成功! 内角点数 = {pattern}")
            # 画出来保存
            cv2.drawChessboardCorners(img, pattern, corners, ret)
            cv2.imwrite(f"matched_{cols}_{rows}.jpg", img)
            print(f"   已保存 matched_{cols}_{rows}.jpg，请查看是否正确。")
            exit()

print("所有尝试均失败，请重新拍照或检查图片质量。")