import cv2
import numpy as np
import glob

# ==============================================
# 1. 请修改下面两个参数（根据你的实际情况）
# ==============================================
SQUARE_SIZE_MM = 22.0   # 你打印的棋盘格每个小方格的边长（毫米），请用尺子量！
PATTERN_SIZE = (8,5)   # 棋盘格内角点数（列数, 行数），如果你的棋盘是 9x6 则不用改
CALIB_IMAGES = "opencv_calib/calib_*.jpg"   # 你的15张照片的命名规则（通配符）
# ==============================================

# 准备标定所需的数据结构
criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)

# 构造世界坐标系中的角点坐标 (Z=0)
objp = np.zeros((PATTERN_SIZE[0] * PATTERN_SIZE[1], 3), np.float32)
objp[:, :2] = np.mgrid[0:PATTERN_SIZE[0], 0:PATTERN_SIZE[1]].T.reshape(-1, 2)
objp *= SQUARE_SIZE_MM   # 单位：毫米

objpoints = []   # 存储3D点
imgpoints = []   # 存储2D点

images = glob.glob(CALIB_IMAGES)
if len(images) == 0:
    print(f"没有找到匹配 {CALIB_IMAGES} 的图片，请检查文件名！")
    exit()

print(f"找到 {len(images)} 张标定图片，开始处理...")

for fname in images:
    img = cv2.imread(fname)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    ret, corners = cv2.findChessboardCorners(gray, PATTERN_SIZE, None)
    if ret:
        objpoints.append(objp)
        corners2 = cv2.cornerSubPix(gray, corners, (11,11), (-1,-1), criteria)
        imgpoints.append(corners2)
        print(f"  {fname} 检测成功")
    else:
        print(f"  {fname} 检测失败，请跳过这张")

if len(objpoints) < 5:
    print("有效图片少于5张，请重新拍摄更多角度！")
    exit()

# 执行标定
print(f"\n正在标定，使用 {len(objpoints)} 张图片...")
ret, mtx, dist, rvecs, tvecs = cv2.calibrateCamera(
    objpoints, imgpoints, gray.shape[::-1], None, None
)

print("\n标定成功！")
print("相机内参矩阵 mtx:\n", mtx)
print("畸变系数 dist:\n", dist)

# 保存结果
np.savez("calib_params.npz", mtx=mtx, dist=dist)
print("\n标定参数已保存至 calib_params.npz")
