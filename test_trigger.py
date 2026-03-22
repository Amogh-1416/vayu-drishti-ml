import base64
from tasks import process_drone_frame

def test_ml_pipeline():
    print("1. Reading test_image.png....")
    try:
        with open("test_image.png", "rb") as image_file:
            encoded_string = base64.b64encode(image_file.read()).decode('utf-8')
    except FileNotFoundError:
        print("Error: test_image.png not found.")
        return

    print("@. Firing the task to Celery via Redis...")
    result = process_drone_frame.delay(encoded_string, 'Alpha-1')
    print(f"Task dispatched successfully. Task ID: {result.id}")
    print("Look at Celery terminal window")

if __name__ == '__main__':
    test_ml_pipeline()