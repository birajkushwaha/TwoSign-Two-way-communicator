import PyInstaller.__main__
import os
import customtkinter
import mediapipe

# Get the paths for required libraries to include their data
ctk_path = os.path.dirname(customtkinter.__file__)
mp_path = os.path.dirname(mediapipe.__file__)

print("🚀 Building 'One-Folder' distribution for installer...")

PyInstaller.__main__.run([
    'app/main.py',                      # Entry point
    '--name=TwoSign',                   # Name of the EXE
    '--windowed',                       # Don't show terminal
    '--icon=app/assests/app_logo.ico',  # Application Icon
    '--onedir',                         # Create a folder (Faster startup for Installer)
    '--distpath=Installer/dist',        # Put build inside Installer folder
    
    # Add project data files
    '--add-data=Models;Models',         
    '--add-data=app/assests;app/assests',
    
    # Add library data files
    f'--add-data={ctk_path};customtkinter',
    f'--add-data={mp_path};mediapipe',
    
    # Hidden imports
    '--hidden-import=google.protobuf',
    '--hidden-import=customtkinter',
    '--hidden-import=PIL.ImageTk',
    '--hidden-import=PIL.Image',
    '--hidden-import=pywin32',
    
    '--clean',
    '--noconfirm',
])
