; -- TwoSign_Installer.iss --
; Professional Setup script for TwoSign
; Requires Inno Setup (https://jrsoftware.org/isdl.php)

[Setup]
AppName=TwoSign
AppVersion=1.0
DefaultDirName={autopf}\TwoSign
DefaultGroupName=TwoSign
UninstallDisplayIcon={app}\TwoSign.exe
OutputDir=.
OutputBaseFilename=TwoSign_Setup
Compression=lzma
SolidCompression=yes
WizardStyle=modern

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"; Flags: unchecked

[Files]
; This assumes you have run 'python Installer/build_folder.py' first
Source: "dist\TwoSign\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{group}\TwoSign"; Filename: "{app}\TwoSign.exe"
Name: "{autodesktop}\TwoSign"; Filename: "{app}\TwoSign.exe"; Tasks: desktopicon

[Run]
Filename: "{app}\TwoSign.exe"; Description: "{cm:LaunchProgram,TwoSign}"; Flags: nowait postinstall skipifsilent
