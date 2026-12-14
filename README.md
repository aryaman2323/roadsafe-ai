# RoadSafe | Bengaluru road damage detection

Upload a road photograph, compare the original with YOLOv8n predictions, and explore geotagged observations on an interactive map. RoadSafe separates camera coverage from predicted damage so a street with no predictions still shows where someone took a photo.

[Installation](#install-after-cloning) · [Start the app](#start-both-services) · [Tests](#tests) · [Training](#training) · [Validation](#validation)

~~~mermaid
flowchart LR
    A[Streamlit upload] --> B[FastAPI]
    B --> C[YOLOv8n + EXIF]
    C --> D[Annotated photograph]
    C -->|Confirmed Bengaluru GPS| E[(PostgreSQL)]
    E --> F[Folium map and class filters]
~~~

## What the model detects

| ID | RDD2022 | Damage | Validation AP at IoU 0.50 |
|---|---|---|---:|
| 0 | D00 | Longitudinal crack | 51.56% |
| 1 | D10 | Transverse crack | 20.10% |
| 2 | D20 | Alligator crack | 57.79% |
| 3 | D40 | Pothole | 61.45% |

**Research prototype.** The 50-epoch model scored 33.47% mAP50 on the India validation split. It returned zero detections on the 17 included Bengaluru observations at 0.25 confidence. An empty heatmap does not establish that a road is undamaged. Review predictions manually.

## Repository guide

| Path | Purpose |
|---|---|
| [backend](backend) | FastAPI, inference, GPS extraction, PostgreSQL storage and legacy SQLite routes |
| [dashboard](dashboard) | Streamlit upload flow, results and interactive maps |
| [model](model) | Trained checkpoint and training code |
| [scripts](scripts) | RDD2022 download and conversion, KartaView retrieval and demo tools |
| [tests](tests) | Unit tests and isolated upload check |
| [validation.json](validation.json) | Full precision, recall and AP results |

## Local setup

Run commands in Windows PowerShell from the folder containing this README. The tested environment used Python 3.11.17, PostgreSQL 18 and CPU inference. Keep the app local. Uploaded files and GPS are sensitive. The app has no authentication.

## Install after cloning

Install Python 3.11 with the Windows py launcher and PostgreSQL 18 with a running local server on port 5432. Use a new database. The repository includes model/best.pt and data/bengaluru.dump. Keep private credentials out of source control.

~~~powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
$env:Path = "C:\Program Files\PostgreSQL\18\bin;$env:Path"
createuser -h 127.0.0.1 -p 5432 -U postgres -P roadsafe_app
createdb -h 127.0.0.1 -p 5432 -U postgres -O roadsafe_app roadsafe
pg_restore --exit-on-error --no-owner --no-privileges -h 127.0.0.1 -p 5432 -U roadsafe_app -d roadsafe data\bengaluru.dump
'host=127.0.0.1 port=5432 dbname=roadsafe user=roadsafe_app' | Set-Content -Encoding ascii data\map.dsn
New-Item -ItemType Directory -Force "$env:APPDATA\postgresql" | Out-Null
notepad "$env:APPDATA\postgresql\pgpass.conf"
~~~

Choose a password for roadsafe_app when prompted. In pgpass.conf add the following line, replacing PASSWORD with the chosen password. Escape literal colons and backslashes with a backslash. Save and close. ROADSAFE_DATABASE_URL overrides data/map.dsn if set.

~~~text
127.0.0.1:5432:*:roadsafe_app:PASSWORD
~~~

## Start both services

Skip processes already running. Run the first block in terminal one and the second in terminal two, both from this directory. Stop each with Ctrl+C.

~~~powershell
$python = ".\.venv\Scripts\python.exe"
& $python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
~~~

~~~powershell
$python = ".\.venv\Scripts\python.exe"
& $python -m streamlit run dashboard/app.py --server.address 127.0.0.1 --server.port 8517
~~~

Open [Dashboard](http://127.0.0.1:8517/) or [API docs](http://127.0.0.1:8000/docs). Map tiles and Leaflet resources need internet. In Detect damage, upload a JPEG with original GPS and confirm the Bengaluru checkbox only for genuine locations. Run detection and check the map save message. Return to Dashboard with camera coverage enabled. Click a marker for the thumbnail and details.

POST /detect accepts multipart file and confirm_bengaluru=true. Fetch annotated_image_url relative to the API. Only confirmed, in-area EXIF uploads qualify for PostgreSQL. Manual coordinates and known demo tags are excluded. EXIF can be edited and cannot prove location. road_map.photos records coverage and road_map.detections holds predictions. No prediction means no heat contribution. The legacy /heatmap and /potholes routes use separate SQLite data. The historical 5-epoch layer is for comparison only.

## Tests

From the project folder with $python set as above, run the suite. To repeat the upload check, create a separate test database once using the fresh installation account. Port 18521 must be available.

~~~powershell
& $python -m pytest -q tests
$env:Path = "C:\Program Files\PostgreSQL\18\bin;$env:Path"
createdb -h 127.0.0.1 -p 5432 -U postgres -O roadsafe_app roadsafe_e2e
pg_restore --exit-on-error --no-owner --no-privileges -h 127.0.0.1 -p 5432 -U roadsafe_app -d roadsafe_e2e data\bengaluru.dump
$env:ROADSAFE_TEST_DATABASE_URL = "host=127.0.0.1 port=5432 dbname=roadsafe_e2e user=roadsafe_app"
& $python tests/run_upload.py
~~~

The test uses Streamlit AppTest, a live HTTP server, real weights and isolated uploads. It saves the photo to the test database and writes RoadSafe-test-map.html. The snapshot has 17 photos. Expect 18 after upload and zero current predictions. This checks generated marker content, not browser interaction.

The [test photograph by pradeep-b-v](https://api.kartaview.org/2.0/photo/1219833581) is a blurred KartaView JPEG with its own published GPS and shot time restored to EXIF. Decoded pixels were unchanged. The timestamp has no verified time zone. The test image and resized KartaView thumbnails are shared under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). See individual map popups for contributors and source links.

## Validation

Use the prepared four-class RDD2022 India dataset outside this repository. Class order is longitudinal crack, transverse crack, alligator crack, pothole.

~~~powershell
& $python -c "from pathlib import Path; from ultralytics import YOLO; YOLO('model/best.pt').val(data=str(Path.home()/'Downloads/RoadSafe-data/RDD2022-India/yolo4/data.yaml'), imgsz=640, batch=8, workers=0, device='cpu', plots=False)"
~~~

50-epoch checkpoint, 1,142 validation images and 1,035 labelled objects. Precision 34.08%, recall 38.43%, mAP50 33.47%, mAP50-95 14.56%. Per-class AP50 in class order was 31.56%, 3.10%, 57.79%, 41.45%. These are validation results. Bengaluru performance needs labelled local data.

## Training

Skip training to use the bundled checkpoint. To reproduce the four-class conversion, run these commands from the project root in PowerShell with a fresh dataset folder.

~~~powershell
$dataset = Join-Path $HOME 'Downloads/RoadSafe-data/RDD2022-India'
.\scripts\Download-RDD2022India.ps1 -Destination $dataset
Expand-Archive "$dataset/RDD2022_India.zip" -DestinationPath "$dataset/raw"
.\.venv\Scripts\python.exe scripts/convert_rdd2022.py $dataset
Compress-Archive -Path "$dataset/yolo4/*" -DestinationPath "$dataset/RDD2022_India_YOLO.zip"
~~~

Open the [Colab notebook](RoadSafe_YOLOv8n.ipynb) in Google Colab, select a GPU runtime and follow the dataset and checkpoint cells. Keep the class order above. Back up model/best.pt before replacing it and restart FastAPI after a change. The five-epoch CPU experiment in scripts/train_cpu.py uses a separate pretrained yolov8n.pt file in the working directory.

Keep the RDD2022 archive and its attribution notice outside the repository. Follow the terms recorded by the [download script](scripts/Download-RDD2022India.ps1). The [KartaView downloader](scripts/download_kartaview.py) stores source records and images outside the project. The historical importer requires a separate legacy prediction database. Use the supplied PostgreSQL snapshot for setup.
