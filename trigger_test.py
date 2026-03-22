import math
from celery import Celery

# Initialize the Celery app to talk to your running worker
app = Celery('vayu_drishti_ml', broker='redis://localhost:6379/0')

def generate_mock_telemetry(start_lat, start_lng, duration_sec, bearing_degrees=90, speed_mps=5):
    telemetry = []
    R = 6378137.0 
    for sec in range(int(duration_sec) + 1): 
        distance = speed_mps * sec
        lat1, lon1, brng = map(math.radians, [start_lat, start_lng, bearing_degrees])
        lat2 = math.asin(math.sin(lat1) * math.cos(distance / R) +
                         math.cos(lat1) * math.sin(distance / R) * math.cos(brng))
        lon2 = lon1 + math.atan2(math.sin(brng) * math.sin(distance / R) * math.cos(lat1),
                                 math.cos(distance / R) - math.sin(lat1) * math.sin(lat2))
        telemetry.append({
            "timestamp_sec": float(sec),
            "lat": round(math.degrees(lat2), 7),
            "lng": round(math.degrees(lon2), 7)
        })
    return telemetry

# --- CONFIGURATION ---
VIDEO_PATH = "C:/Users/vadhu/Amogh/MajorProject/destroyed_town.mp4" # Use absolute path
DURATION = 20  # Length of your video
START_LAT = 17.3850
START_LNG = 78.4867

if __name__ == "__main__":
    print(f"🚀 Manually triggering Vayu-Drishti-ML for: {VIDEO_PATH}")
    
    # 1. Generate the fake flight path
    telemetry = generate_mock_telemetry(START_LAT, START_LNG, DURATION)
    
    # 2. Push directly to the Celery worker
    app.send_task(
        'process_drone_video', 
        kwargs={
            'video_path': VIDEO_PATH, 
            'telemetry_data': telemetry
        }
    )
    print("✅ Task sent to Redis! Check your Celery worker terminal.")