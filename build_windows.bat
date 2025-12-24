@echo off
echo Building Image Classifier for Windows...
pip install pyinstaller tensorflow pillow numpy
pyinstaller --name "ImageClassifier" --onedir --windowed --clean --noconfirm --contents-directory "libs" sort_app.py

echo Creating Distribution Folder...
mkdir Distribution
mkdir Distribution\model
copy mobilenet_v2_classifier.keras Distribution\model\

echo Moving Executable...
move dist\ImageClassifier Distribution\ImageClassifier_App

echo Done! Your app is in the Distribution folder.
pause
