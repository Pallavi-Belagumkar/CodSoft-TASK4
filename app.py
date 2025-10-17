import cv2
import face_recognition
import numpy as np
import os


KNOWN_FACES_DIR = "known_faces"  

TOLERANCE = 0.6  

FRAME_THICKNESS = 3
FONT_THICKNESS = 2
MODEL = "hog"  


print("Loading known faces...")
known_faces = []
known_names = []

for name in os.listdir(KNOWN_FACES_DIR):
    for filename in os.listdir(f"{KNOWN_FACES_DIR}/{name}"):
        image = face_recognition.load_image_file(f"{KNOWN_FACES_DIR}/{name}/{filename}")
        encoding = face_recognition.face_encodings(image)
        if len(encoding) > 0:
            known_faces.append(encoding[0])
            known_names.append(name)

print(f"Loaded {len(known_faces)} known faces.")


video = cv2.VideoCapture(0)  

while True:
    ret, image = video.read()
    if not ret:
        break


    small_frame = cv2.resize(image, (0, 0), fx=0.25, fy=0.25)
    rgb_small_frame = small_frame[:, :, ::-1] 
    

   
   
    face_locations = face_recognition.face_locations(rgb_small_frame, model=MODEL)
    face_encodings = face_recognition.face_encodings(rgb_small_frame, face_locations)

    for face_encoding, face_location in zip(face_encodings, face_locations):
     
     
        results = face_recognition.compare_faces(known_faces, face_encoding, TOLERANCE)
        face_distances = face_recognition.face_distance(known_faces, face_encoding)

        if True in results:
            match_index = np.argmin(face_distances)
            name = known_names[match_index]
        else:
            name = "Unknown"



        top, right, bottom, left = face_location
        top *= 4
        right *= 4
        bottom *= 4
        left *= 4

 
 
        color = (0, 255, 0) if name != "Unknown" else (0, 0, 255)
        cv2.rectangle(image, (left, top), (right, bottom), color, FRAME_THICKNESS)
        cv2.putText(image, name, (left, top - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, FONT_THICKNESS)

    cv2.imshow("Face Recognition", image)

  
  
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

video.release()
cv2.destroyAllWindows()
