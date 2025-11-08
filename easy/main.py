import cv2
import numpy as np
import matplotlib.pyplot as plt

# Read the color image
img = cv2.imread("pepper.png")
img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

# 1️⃣ Smoothing - Averaging Filter
avg_kernel = np.ones((5,5), np.float32) / 25
img_avg = cv2.filter2D(img, -1, avg_kernel)

# 2️⃣ Smoothing - Gaussian Filter
img_gauss = cv2.GaussianBlur(img, (5,5), 0)

# 3️⃣ Sharpening - Laplacian Filter
lap = cv2.Laplacian(img, cv2.CV_64F)
lap = np.uint8(np.absolute(lap))
img_sharp = cv2.subtract(img, lap)

# Display Results
titles = ['Original Image', 'Averaging Filter', 'Gaussian Filter', 'Sharpened (Laplacian)']
images = [img, img_avg, img_gauss, img_sharp]

plt.figure(figsize=(10,8))
for i in range(4):
    plt.subplot(2,2,i+1)
    plt.imshow(images[i])
    plt.title(titles[i])
    plt.axis('off')
plt.show()
