import cv2
from deepface import DeepFace

# Load the pre-trained Haar Cascade Classifier for face detection
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

# Start video capture
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Error: Could not open camera.")
    exit()

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Convert frame to grayscale for Haar Cascade detection
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))

    for (x, y, w, h) in faces:
        # Extract the face ROI (Region of Interest) for DeepFace
        face_roi = frame[y:y + h, x:x + w]

        try:
            # Analyze emotion using DeepFace
            # enforce_detection=False prevents the code from crashing if the face is blurry
            results = DeepFace.analyze(face_roi, actions=['emotion'], enforce_detection=False)
            
            # DeepFace returns a list (in case of multiple faces)
            dominant_emotion = results[0]['dominant_emotion']
            
            # Set color for the text (BGR)
            txt_color = (0, 255, 0) # Green

            # Draw rectangle and text
            cv2.rectangle(frame, (x, y), (x + w, y + h), (255, 0, 0), 2)
            cv2.putText(frame, dominant_emotion, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, txt_color, 2)
        
        except Exception as e:
            print(f"Analysis error: {e}")

    # Display the resulting frame
    cv2.imshow('Emotion Detection - Press q to Quit', frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()