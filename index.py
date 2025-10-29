from recog_folder import faces as f
from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
import requests
import cv2
import tempfile
import os
from fastapi import File, UploadFile
import numpy as np
import orjson

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# تابع تبدیل numpy به فرمت JSON
def numpy_to_python(obj):
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, dict):
        return {str(k): numpy_to_python(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [numpy_to_python(i) for i in obj]
    return obj

# استفاده از orjson با default
def orjson_dumps(v, *, default):
    return orjson.dumps(v, default=default).decode()

app.json = orjson_dumps  # جایگزین json داخلی

@app.get("/faces_recognation_image")
async def get_face_recognation_image(image: str):
    print(f"دریافت URL: {image}")

    # مرحله ۱: دانلود تصویر
    try:
        response = requests.get(image, timeout=15)
        response.raise_for_status()
        print("تصویر با موفقیت دانلود شد!")
    except Exception as e:
        print(f"خطا در دانلود تصویر: {e}")
        raise HTTPException(status_code=400, detail=f"نمی‌توان تصویر را دانلود کرد: {e}")

    # مرحله ۲: ذخیره در فایل موقت
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".jpg") as tmp_file:
            tmp_file.write(response.content)
            temp_path = tmp_file.name
        print(f"تصویر در مسیر موقت ذخیره شد: {temp_path}")
    except Exception as e:
        print(f"خطا در ذخیره تصویر: {e}")
        raise HTTPException(status_code=500, detail=f"خطا در ذخیره تصویر: {e}")

    # مرحله ۳: پردازش
    try:
        raw_result = f.face_recognizer_image(temp_path)
        print("پردازش با موفقیت انجام شد.")

        # تبدیل با تابع سفارشی + orjson
        json_compatible = numpy_to_python(raw_result)
        return JSONResponse(content=json_compatible)

    except Exception as e:
        error_msg = str(e)
        if "Face could not be detected" in error_msg:
            return JSONResponse(content={
                "error": "face_not_detected",
                "message": "چهره‌ای در تصویر پیدا نشد.",
                "details": error_msg
            })
        else:
            print(f"خطای غیرمنتظره: {e}")
            raise HTTPException(status_code=500, detail=f"خطا در پردازش: {error_msg}")
    finally:
        if os.path.exists(temp_path):
            os.remove(temp_path)
            print(f"فایل موقت حذف شد: {temp_path}")

@app.post("/realtime")
async def get_realtime_face_recognation_image(frame: UploadFile = File(...)):
    try:
        contents = await frame.read()
        npimg = np.frombuffer(contents, np.uint8)
        img = cv2.imdecode(npimg, cv2.IMREAD_COLOR)

        result = f.face_recognizer_image(img)
        json_compatible = numpy_to_python(result)
        return JSONResponse(content=json_compatible)

    except Exception as e:
        return JSONResponse(content={"error": "processing_failed", "details": str(e)}, status_code=500)



if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)
    