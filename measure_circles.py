import cv2
import numpy as np

# ==============================================
REAL_SIZES_MM = [30, 50, 70]   # [小, 中, 大] 的实际直径（毫米）
USE_UNDISTORT = False          # 设为 True 则进行畸变校正（可能失败），False 则跳过
# ==============================================

# 加载标定参数（只是为了打印信息，实际可能不用）
try:
    data = np.load("calib_params.npz")
    mtx = data['mtx']
    dist = data['dist']
    print("加载标定参数成功")
except FileNotFoundError:
    print("未找到 calib_params.npz，将不使用标定参数")
    mtx = None
    dist = None

# 读取圆图
img = cv2.imread("opencv_calib/circles.jpg")
if img is None:
    # 尝试根目录
    img = cv2.imread("circles.jpg")
if img is None:
    print("找不到 circles.jpg，请放在 opencv_calib 文件夹下或根目录")
    exit()

# 如果需要去畸变（但可能导致检测失败，默认关闭）
if USE_UNDISTORT and mtx is not None:
    h, w = img.shape[:2]
    img_undist = cv2.undistort(img, mtx, dist, None, mtx)
    print("已应用畸变校正")
else:
    img_undist = img.copy()
    print("ℹ未进行畸变校正，使用原始图像")

# 灰度、二值化、形态学
gray = cv2.cvtColor(img_undist, cv2.COLOR_BGR2GRAY)
_, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
kernel = np.ones((5, 5), np.uint8)
binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)

# 【调试】显示二值化图像，检查圆是否完整
cv2.imshow("Binary (二值化)", binary)
cv2.waitKey(1)  # 短暂显示，不会阻塞

# 查找轮廓
contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

candidates = []
for cnt in contours:
    area = cv2.contourArea(cnt)
    if area < 50:
        continue
    (x, y), radius = cv2.minEnclosingCircle(cnt)
    r = int(radius)
    candidates.append((r, cnt, (int(x), int(y))))

candidates.sort(key=lambda c: c[0])

print(f"\n检测到 {len(candidates)} 个候选轮廓（面积>50）")
if len(candidates) < 3:
    print("候选圆少于3个，尝试降低面积阈值...")
    # 重新用更小的面积阈值再试一次
    candidates = []
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < 20:   # 降低阈值
            continue
        (x, y), radius = cv2.minEnclosingCircle(cnt)
        r = int(radius)
        candidates.append((r, cnt, (int(x), int(y))))
    candidates.sort(key=lambda c: c[0])
    print(f"重新检测后，找到 {len(candidates)} 个候选")

if len(candidates) < 3:
    print("候选圆仍然不足3个，请检查图片或调整二值化参数")
    exit()

print("--- 候选像素半径列表 ---")
for i, (r, _, _) in enumerate(candidates):
    print(f"  {i+1}. 半径 = {r} px")

# 用最大的候选圆作为参照物计算比例尺
biggest_r = candidates[-1][0]
biggest_real_r = REAL_SIZES_MM[-1] / 2
scale = biggest_r / biggest_real_r
print(f"\n推算比例尺: {scale:.2f} 像素/毫米")

# 按真实尺寸匹配
expected = [(size / 2) * scale for size in REAL_SIZES_MM]
selected = []
used = set()

for target_r in expected:
    best = None
    best_diff = float('inf')
    best_idx = -1
    for idx, (r, _, _) in enumerate(candidates):
        if idx in used:
            continue
        diff = abs(r - target_r)
        if diff < best_diff:
            best_diff = diff
            best = candidates[idx]
            best_idx = idx
    if best:
        selected.append(best)
        used.add(best_idx)

selected.sort(key=lambda c: c[0])

names = ["小圆", "中圆", "大圆"]
print("\n最终匹配结果：")
for i, (r, _, _) in enumerate(selected):
    print(f"  {names[i]}: 像素半径={r}px, 实际直径={REAL_SIZES_MM[i]}mm")

# 绘制结果
result = img_undist.copy()
colors = [(0, 0, 255), (0, 255, 0), (255, 0, 0)]
for i, (r, _, (x, y)) in enumerate(selected):
    cv2.circle(result, (x, y), r, colors[i], 3)
    cv2.circle(result, (x, y), 2, colors[i], -1)
    cv2.putText(result, f"{names[i]} {REAL_SIZES_MM[i]}mm",
                (x - 40, y - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.7, colors[i], 2)

cv2.imshow("最终检测结果", result)
cv2.imwrite("result_final_no_undistort.jpg", result)
cv2.waitKey(0)
cv2.destroyAllWindows()

print("\n结果图已保存为 result_final_no_undistort.jpg")
print("请用尺子量纸上的三个圆，对比程序输出的直径！")