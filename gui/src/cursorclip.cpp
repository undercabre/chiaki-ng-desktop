// SPDX-License-Identifier: LicenseRef-AGPL-3.0-only-OpenSSL

#include "cursorclip.h"

#ifdef Q_OS_WIN
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>

static bool clip_active = false;

void CursorClipToWindow(QWindow *window)
{
	HWND hwnd = reinterpret_cast<HWND>(window->winId());
	RECT client;
	if (!hwnd || !GetClientRect(hwnd, &client))
		return;
	POINT tl = { client.left, client.top };
	POINT br = { client.right, client.bottom };
	ClientToScreen(hwnd, &tl);
	ClientToScreen(hwnd, &br);
	// Central half of the window, in physical pixels: the cursor never
	// reaches an edge, so it cannot leave the window between warps.
	const LONG w = br.x - tl.x, h = br.y - tl.y;
	if (w < 8 || h < 8)
		return;
	RECT clip = { tl.x + w / 4, tl.y + h / 4, br.x - w / 4, br.y - h / 4 };
	RECT current;
	if (clip_active && GetClipCursor(&current) && EqualRect(&current, &clip))
		return;
	ClipCursor(&clip);
	clip_active = true;
}

void CursorClipRelease()
{
	if (!clip_active)
		return;
	ClipCursor(nullptr);
	clip_active = false;
}


#include <QAbstractNativeEventFilter>
#include <QCoreApplication>
#include <vector>

namespace {
class RawMouseFilter : public QAbstractNativeEventFilter
{
public:
	std::function<void(long, long)> on_move;
	bool nativeEventFilter(const QByteArray &type, void *message, qintptr *) override
	{
		if (type != "windows_generic_MSG")
			return false;
		const MSG *msg = static_cast<const MSG *>(message);
		if (msg->message != WM_INPUT || !on_move)
			return false;
		UINT size = 0;
		if (GetRawInputData(reinterpret_cast<HRAWINPUT>(msg->lParam), RID_INPUT, nullptr, &size, sizeof(RAWINPUTHEADER)) != 0 || !size)
			return false;
		buf.resize(size);
		if (GetRawInputData(reinterpret_cast<HRAWINPUT>(msg->lParam), RID_INPUT, buf.data(), &size, sizeof(RAWINPUTHEADER)) != size)
			return false;
		const RAWINPUT *ri = reinterpret_cast<const RAWINPUT *>(buf.data());
		if (ri->header.dwType == RIM_TYPEMOUSE && !(ri->data.mouse.usFlags & MOUSE_MOVE_ABSOLUTE) &&
			(ri->data.mouse.lLastX || ri->data.mouse.lLastY))
			on_move(ri->data.mouse.lLastX, ri->data.mouse.lLastY);
		return false;
	}
private:
	std::vector<unsigned char> buf;
};
RawMouseFilter *raw_filter = nullptr;
}

bool RawMouseEnable(QWindow *window, std::function<void(long, long)> on_move)
{
	if (qEnvironmentVariableIntValue("CHIAKI_MOUSE_NO_RAW"))
		return false;
	HWND hwnd = reinterpret_cast<HWND>(window->winId());
	if (!hwnd)
		return false;
	RAWINPUTDEVICE rid = {};
	rid.usUsagePage = 0x01; // generic desktop
	rid.usUsage = 0x02;     // mouse
	rid.dwFlags = 0;        // only while the window has focus; normal mouse messages still flow
	rid.hwndTarget = hwnd;
	if (!RegisterRawInputDevices(&rid, 1, sizeof(rid)))
		return false;
	if (!raw_filter) {
		raw_filter = new RawMouseFilter;
		QCoreApplication::instance()->installNativeEventFilter(raw_filter);
	}
	raw_filter->on_move = std::move(on_move);
	return true;
}

void RawMouseDisable()
{
	if (raw_filter)
		raw_filter->on_move = nullptr;
}

#else

void CursorClipToWindow(QWindow *) {}
void CursorClipRelease() {}
bool RawMouseEnable(QWindow *, std::function<void(long, long)>) { return false; }
void RawMouseDisable() {}

#endif
