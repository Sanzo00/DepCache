import matplotlib.pyplot as plt
import numpy as np
import json

# 读取 JSON 文件
with open('entities.log', 'r', encoding='utf-8') as file:
    data = json.load(file)

# 提取访问频次数据
entity_frequency = data[-1].get("entity_frequency", '')
access_counts = sorted([item[1] for item in entity_frequency], reverse=True)

# 计算 CDF
access_counts = np.array(access_counts)
cdf = np.cumsum(access_counts) / sum(access_counts)

# 生成x轴的比例
n = len(cdf)
x = np.arange(0, n) * 100 / n

# 绘制 CDF 曲线
plt.figure(figsize=(4, 3))
plt.step(x, cdf, where='post', label='CDF', color='blue')
plt.xlabel('Ratio of entities (%)', fontsize=15)
plt.ylabel('CDF', fontsize=15)
plt.grid(True)
plt.title('rgb dataset', fontsize=15)

# 添加红点 (60, 0.8) 和标签
plt.plot(60, 0.8, 'ro')  # 红色圆点
plt.text(60, 0.82, '60%', fontsize=12, color='red', ha='right')

# 添加均匀分布的橙色线，x范围为(0, 100)，y范围为(0, 1)
x_uniform = np.linspace(0, 100, 10)  # 生成10个等间距的x数据点
y_uniform = np.linspace(0, 1, 10)  # 生成10个等间距的y数据点
plt.plot(x_uniform, y_uniform, label='Uniform Distribution', color='orange')

# 保存图像
plt.savefig('cdf_access_counts.png', dpi=300, bbox_inches='tight')
