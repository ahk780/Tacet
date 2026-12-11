; Additions to the installer Tauri generates.

; Windows keeps a second note beside a start-up entry: whether Task Manager has it switched on.
; The uninstaller removes the entry itself; this removes the note as well, so that nothing of
; Tacet is left in the registry. An update keeps both.
!macro NSIS_HOOK_POSTUNINSTALL
  ${If} $UpdateMode <> 1
    DeleteRegValue HKCU "Software\Microsoft\Windows\CurrentVersion\Explorer\StartupApproved\Run" "${PRODUCTNAME}"
  ${EndIf}
!macroend
