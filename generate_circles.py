import cv2
import numpy as np

# 创建一张 A4 比例的白纸 (2100x2970 像素，模拟 210mm x 297mm，分辨率 10px/mm)
img = np.ones((2970, 2100), dtype=np.uint8) * 255

# 定义圆心坐标和物理直径 (单位: mm)，按大中小排列
# 注意：这里的 (x, y) 是像素坐标，按 10px/mm 换算
circles_info = [
    {"center": (550, 1000), "radius_mm": 15, "name": "小"},  # 直径 30mm
    {"center": (1050, 1500), "radius_mm": 25, "name": "中"}, # 直径 50mm
    {"center": (1550, 1000), "radius_mm": 35, "name": "大"}  # 直径 70mm
]

for c in circles_info:
    # 像素半径 = 毫米半径 * 10 (因为分辨率设为了 10px/mm)
    r_px = int(c["radius_mm"] * 10)
    cv2.circle(img, c["center"], r_px, 0, -1)  # -1 表示填充实心黑色
    # 在圆旁边标注设计尺寸（方便你肉眼核对）
    cv2.putText(img, f"{c['name']}: {c['radius_mm']*2}mm",
                (c["center"][0]-30, c["center"][1]-r_px-20),
                cv2.FONT_HERSHEY_SIMPLEX, 1, 0, 2)

# 保存为高清图片，用 A4 纸打印出来（打印时不要缩放，选“实际大小”）
cv2.imwrite("printed_circles.png", img)
print("已生成 printed_circles.png，请用 A4 纸 100% 比例打印出来。")
