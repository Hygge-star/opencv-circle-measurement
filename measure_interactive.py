import cv2
import numpy as np

# 全局变量用于记录鼠标点击
points = []
image = None
clone = None

def click_event(event, x, y, flags, param):
    global points, image, clone
    if event == cv2.EVENT_LBUTTONDOWN:
        points.append((x, y))
        cv2.circle(image, (x, y), 5, (0, 255, 0), -1)
        if len(points) == 2:
            cv2.line(image, points[0], points[1], (0, 255, 0), 2)
            # 计算像素距离
            dist_px = np.sqrt((points[0][0]-points[1][0])**2 + (points[0][1]-points[1][1])**2)
            print(f"已选两点，像素距离 = {dist_px:.2f} px")
            print("请在弹出的控制台输入这段距离的实际长度（毫米）：")
        cv2.imshow("点击标尺 (选两个已知距离的点)", image)

# 1. 加载图片
img = cv2.imread("opencv_calib/circles.jpg")
if img is None:
    img = cv2.imread("circles.jpg")
if img is None:
    print("找不到图片")
    exit()

image = img.copy()
clone = img.copy()
cv2.imshow("点击标尺 (选两个已知距离的点)", image)
cv2.setMouseCallback("点击标尺 (选两个已知距离的点)", click_event)
print("👉 请在图片上用鼠标左键依次点击两个点（例如：你画的圆的直径、或者纸上的刻度线）")
print("👉 选完后，程序会自动计算比例尺并检测所有圆。")

# 等待用户点击
cv2.waitKey(0)
cv2.destroyAllWindows()

if len(points) != 2:
    print("未选择两个点，程序退出")
    exit()

# 计算像素距离
px_dist = np.sqrt((points[0][0]-points[1][0])**2 + (points[0][1]-points[1][1])**2)

# 让用户输入实际长度（单位：毫米）
try:
    real_mm = float(input(f"请输入这两个点之间的实际长度（毫米）："))
except:
    print("输入无效，退出")
    exit()

scale = px_dist / real_mm  # 像素/毫米
print(f"📏 计算得到比例尺: {scale:.3f} 像素/毫米")

# ==================== 以下自动检测圆 ====================
gray = cv2.cvtColor(clone, cv2.COLOR_BGR2GRAY)
_, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
kernel = np.ones((5, 5), np.uint8)
binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)

contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

circles = []
for cnt in contours:
    area = cv2.contourArea(cnt)
    if area < 50:
        continue
    (x, y), radius = cv2.minEnclosingCircle(cnt)
    r = int(radius)
    circles.append((r, (int(x), int(y))))

circles.sort(key=lambda c: c[0], reverse=True)  # 从大到小排

print(f"\n🔍 检测到 {len(circles)} 个圆（按大小排序）")
result = clone.copy()
colors = [(0, 0, 255), (0, 255, 0), (255, 0, 0), (255,255,0), (255,0,255)]

for i, (r, (x, y)) in enumerate(circles):
    # 物理直径 = 像素直径 / 比例尺
    dia_px = 2 * r
    dia_mm = dia_px / scale
    print(f"  圆{i+1}: 像素半径={r}px, 物理直径={dia_mm:.2f} mm")

    color = colors[i % len(colors)]
    cv2.circle(result, (x, y), r, color, 2)
    cv2.putText(result, f"{dia_mm:.1f}mm", (x-20, y-10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

# 在图上画出你选的标尺
cv2.line(result, points[0], points[1], (255, 255, 0), 2)
cv2.putText(result, f"Scale: {scale:.2f} px/mm", (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2)

cv2.imshow("最终检测结果 (无需输入圆的尺寸)", result)
cv2.imwrite("result_real_measure.jpg", result)
cv2.waitKey(0)
cv2.destroyAllWindows()

print("\n结果已保存为 result_real_measure.jpg")
print("程序完全靠自己计算，没有依赖任何‘预设的圆尺寸’。")