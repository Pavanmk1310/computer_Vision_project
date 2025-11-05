import cv2
from deepface import DeepFace

# Path to image (replace with your image path)
image_path = r"C:\Users\pavan\Downloads\car-detection\face.jpg"

# Step 1: Load image using OpenCV
image = cv2.imread(image_path)
if image is None:
    raise ValueError("Image not found. Please check the path.")

# Step 2: Analyze facial attributes
print("Analyzing face... (this may take a few seconds)")
analysis = DeepFace.analyze(img_path=image_path, actions=['age', 'gender', 'emotion', 'race'])

# Step 3: Display analysis results
print("\n===== Facial Analysis Results =====")
print(f"Age: {analysis[0]['age']}")
print(f"Gender: {analysis[0]['dominant_gender']}")
print(f"Emotion: {analysis[0]['dominant_emotion']}")

# Step 4: Show the image with a label
label = f"{analysis[0]['dominant_gender']}, {analysis[0]['age']} yrs"
cv2.putText(image, label, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
cv2.imshow("Facial Analysis", image)
cv2.waitKey(0)
cv2.destroyAllWindows()
