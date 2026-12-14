import os,sys
from pathlib import Path
os.environ['YOLO_OFFLINE']='true'
os.environ['YOLO_AUTOINSTALL']='false'
from ultralytics import YOLO,settings
settings.update({'sync':False})
d=Path(sys.argv[1])
model=YOLO('yolov8n.pt')
def progress(trainer):
 if trainer.batch_i%50==0: print('STEP',trainer.epoch,trainer.batch_i,flush=True)
model.train(data=str(d/'yolo4/data.yaml'),project=str(d/'runs'),name='roadsafe',device='cpu',epochs=5,imgsz=320,batch=16,workers=0,freeze=10,plots=False,amp=False,close_mosaic=1,optimizer='AdamW',lr0=0.001,warmup_epochs=0.5,seed=42,save=True)
print(model.trainer.best)
