# Pokes the running Tacet the way Windows does when someone uses its tray icon or presses a
# hotkey. One action per call; prints one line of JSON.
#
#   left                 a left click on the tray icon
#   menu-list            open the tray menu, read its items, close it again
#   menu-pick <text>     open the tray menu and click the item with that text
#   hotkey               press Ctrl+Alt+Shift+F11 on the (virtual) keyboard
#   hide                 close the main window (what the X button does)
#   visible              is the main window visible?
param([string]$Action, [string]$Text = "", [string]$ProcessName = "tacet-desktop")

Add-Type @"
using System;
using System.Text;
using System.Collections.Generic;
using System.Runtime.InteropServices;
public static class Poke {
    [DllImport("user32.dll", CharSet = CharSet.Unicode)] public static extern IntPtr FindWindowEx(IntPtr parent, IntPtr after, string cls, string title);
    [DllImport("user32.dll")] public static extern uint GetWindowThreadProcessId(IntPtr hWnd, out uint pid);
    [DllImport("user32.dll")] public static extern bool PostMessage(IntPtr hWnd, uint msg, IntPtr w, IntPtr l);
    [DllImport("user32.dll")] public static extern IntPtr SendMessage(IntPtr hWnd, uint msg, IntPtr w, IntPtr l);
    [DllImport("user32.dll")] public static extern bool IsWindowVisible(IntPtr hWnd);
    [DllImport("user32.dll")] public static extern int GetMenuItemCount(IntPtr menu);
    [DllImport("user32.dll")] public static extern uint GetMenuItemID(IntPtr menu, int pos);
    [DllImport("user32.dll")] public static extern uint GetMenuState(IntPtr menu, uint item, uint flags);
    [DllImport("user32.dll", CharSet = CharSet.Unicode)] public static extern int GetMenuString(IntPtr menu, uint item, StringBuilder text, int max, uint flags);
    [DllImport("user32.dll")] public static extern uint SendInput(uint count, INPUT[] inputs, int size);

    [StructLayout(LayoutKind.Sequential)] public struct KEYBDINPUT { public ushort vk; public ushort scan; public uint flags; public uint time; public IntPtr extra; }
    [StructLayout(LayoutKind.Explicit)] public struct INPUT { [FieldOffset(0)] public uint type; [FieldOffset(8)] public KEYBDINPUT ki; [FieldOffset(8)] public long pad1; [FieldOffset(16)] public long pad2; [FieldOffset(24)] public long pad3; [FieldOffset(32)] public long pad4; }

    public static List<IntPtr> Windows(string cls, uint pid, bool messageOnly) {
        var found = new List<IntPtr>();
        IntPtr parent = messageOnly ? new IntPtr(-3) : IntPtr.Zero;
        IntPtr at = IntPtr.Zero;
        for (;;) {
            at = FindWindowEx(parent, at, cls, null);
            if (at == IntPtr.Zero) break;
            uint owner; GetWindowThreadProcessId(at, out owner);
            if (owner == pid) found.Add(at);
        }
        return found;
    }

    public static void Chord(ushort[] keys) {
        var inputs = new INPUT[keys.Length * 2];
        for (int i = 0; i < keys.Length; i++) { inputs[i].type = 1; inputs[i].ki.vk = keys[i]; }
        for (int i = 0; i < keys.Length; i++) { int j = keys.Length + i; inputs[j].type = 1; inputs[j].ki.vk = keys[keys.Length - 1 - i]; inputs[j].ki.flags = 2; }
        SendInput((uint)inputs.Length, inputs, Marshal.SizeOf(typeof(INPUT)));
    }
}
"@

$WM_CLOSE = 0x0010; $WM_KEYDOWN = 0x0100; $WM_CANCELMODE = 0x001F
$WM_LBUTTONUP = 0x0202; $WM_RBUTTONUP = 0x0205
$TrayMessage = 6002          # the tray library's own message
$MN_GETHMENU = 0x01E1; $MN_BUTTONDOWN = 0x01ED; $MN_BUTTONUP = 0x01EF
$MF_BYPOSITION = 0x400; $MF_SEPARATOR = 0x800; $MF_CHECKED = 0x8

$tacet = Get-Process -Name $ProcessName -ErrorAction Stop | Select-Object -First 1
$processId = [uint32]$tacet.Id

function Get-Tray {
    $found = [Poke]::Windows("tray_icon_app", $processId, $false)
    if ($found.Count -eq 0) { $found = [Poke]::Windows("tray_icon_app", $processId, $true) }
    if ($found.Count -eq 0) { throw "Tacet has no tray icon window." }
    $found[0]
}

# Wait until no menu of Tacet's is open (one may still be closing). Returns whether none is.
function Wait-MenuClosed {
    for ($i = 0; $i -lt 30; $i++) {
        if ([Poke]::Windows("#32768", $processId, $false).Count -eq 0) { return $true }
        Start-Sleep -Milliseconds 100
    }
    $false
}

function Open-Menu {
    $tray = Get-Tray
    # A menu asked for by a message, and not by a real click on the icon, has no claim to the
    # foreground: while somebody is using the computer, Windows may not show it, or may close
    # it at once. So it is asked for up to three times.
    for ($attempt = 0; $attempt -lt 3; $attempt++) {
        [void](Wait-MenuClosed)
        [void][Poke]::PostMessage($tray, $TrayMessage, [IntPtr]::Zero, [IntPtr]$WM_RBUTTONUP)
        for ($i = 0; $i -lt 40; $i++) {
            Start-Sleep -Milliseconds 50
            $popups = [Poke]::Windows("#32768", $processId, $false)
            if ($popups.Count -gt 0) {
                $menu = [Poke]::SendMessage($popups[0], $MN_GETHMENU, [IntPtr]::Zero, [IntPtr]::Zero)
                if ($menu -ne [IntPtr]::Zero) { return @{ tray = $tray; menu = $menu } }
            }
        }
    }
    throw "The tray menu did not open."
}

function Read-Menu($menu) {
    $items = @()
    $count = [Poke]::GetMenuItemCount($menu)
    for ($pos = 0; $pos -lt $count; $pos++) {
        $state = [Poke]::GetMenuState($menu, [uint32]$pos, $MF_BYPOSITION)
        if ($state -band $MF_SEPARATOR) { $items += @{ separator = $true }; continue }
        $label = New-Object System.Text.StringBuilder 200
        [void][Poke]::GetMenuString($menu, [uint32]$pos, $label, 200, $MF_BYPOSITION)
        $items += @{ text = $label.ToString(); checked = [bool]($state -band $MF_CHECKED) }
    }
    $items
}

switch ($Action) {
    "left" {
        [void][Poke]::PostMessage((Get-Tray), $TrayMessage, [IntPtr]::Zero, [IntPtr]$WM_LBUTTONUP)
        @{ done = $true } | ConvertTo-Json -Compress
    }
    "menu-list" {
        $open = Open-Menu
        $items = Read-Menu $open.menu
        [void][Poke]::PostMessage($open.tray, $WM_CANCELMODE, [IntPtr]::Zero, [IntPtr]::Zero)
        [void](Wait-MenuClosed)
        @{ items = $items } | ConvertTo-Json -Compress -Depth 4
    }
    "menu-pick" {
        # The menu can close under our hands (see Open-Menu): then nothing was chosen, and it
        # is opened again.
        $popup = $null
        for ($attempt = 0; $attempt -lt 3 -and -not $popup; $attempt++) {
            $open = Open-Menu
            $items = Read-Menu $open.menu
            $position = -1
            for ($i = 0; $i -lt $items.Count; $i++) { if (-not $items[$i].separator -and $items[$i].text -eq $Text) { $position = $i; break } }
            if ($position -lt 0) {
                [void][Poke]::PostMessage($open.tray, $WM_CANCELMODE, [IntPtr]::Zero, [IntPtr]::Zero)
                throw "The tray menu has no item `"$Text`"."
            }
            $popups = [Poke]::Windows("#32768", $processId, $false)
            if ($popups.Count -gt 0) { $popup = $popups[0] }
        }
        if (-not $popup) { throw "The tray menu closed before an item could be chosen." }
        # A click on that item, told to the menu by its place in the list and not by where
        # the mouse pointer is: somebody moving the mouse meanwhile does not change the choice.
        [void][Poke]::PostMessage($popup, $MN_BUTTONDOWN, [IntPtr]$position, [IntPtr]::Zero)
        [void][Poke]::PostMessage($popup, $MN_BUTTONUP, [IntPtr]$position, [IntPtr]::Zero)
        @{ picked = $Text; position = $position; menu_closed = (Wait-MenuClosed) } | ConvertTo-Json -Compress
    }
    "hotkey" {
        # Ctrl, Alt, Shift, F11
        [Poke]::Chord([uint16[]](0x11, 0x12, 0x10, 0x7A))
        @{ done = $true } | ConvertTo-Json -Compress
    }
    "hide" {
        [void](Wait-MenuClosed)
        $closed = 0
        foreach ($w in [Poke]::Windows("Tauri Window", $processId, $false)) {
            if ([Poke]::IsWindowVisible($w)) { [void][Poke]::PostMessage($w, $WM_CLOSE, [IntPtr]::Zero, [IntPtr]::Zero); $closed++ }
        }
        @{ done = $true; closed = $closed } | ConvertTo-Json -Compress
    }
    "visible" {
        $windows = [Poke]::Windows("Tauri Window", $processId, $false)
        $any = $false
        foreach ($w in $windows) { if ([Poke]::IsWindowVisible($w)) { $any = $true } }
        @{ visible = $any; windows = $windows.Count } | ConvertTo-Json -Compress
    }
    default { throw "Unknown action `"$Action`"." }
}
