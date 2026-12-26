"""Window management for one video or optical-flow prediction."""

import threading


def _native_windows():
    import cv2

    # Even headless macOS wheels can ship Cocoa. Avoid probing Qt with a
    # window: without a display the process can abort before Python can catch it.
    return any(
        line.strip().startswith("GUI:")
        and line.split(":", 1)[1].strip().upper() in {"COCOA", "WIN32", "WIN32UI"}
        for line in cv2.getBuildInformation().splitlines()
    )


class Preview:
    """Display BGR frames. A close request or q stops the whole prediction."""

    def __init__(self):
        self.native = _native_windows()
        self.windows = {}
        self.root = None
        self.stopped = False

    def stop(self, event=None):
        self.stopped = True

    def show(self, name, frame):
        import cv2

        if threading.current_thread() is not threading.main_thread():
            raise RuntimeError(
                "Run show=True on the main thread or use save=True instead."
            )
        if self.native:
            try:
                cv2.imshow(name, frame)
                self.windows[name] = None
                return cv2.waitKey(1) & 0xFF == ord("q")
            except cv2.error as exc:
                raise RuntimeError(
                    "show=True needs a desktop display. Use save=True instead."
                ) from exc

        try:
            import tkinter as tk

            from PIL import Image, ImageTk
        except ImportError as exc:
            raise RuntimeError(
                "show=True requires Tk support (python3-tk on Debian/Ubuntu) or use save=True instead."
            ) from exc

        try:
            if self.root is None:
                self.root = tk.Tk()
                self.root.withdraw()
            if name not in self.windows:
                window = tk.Toplevel(self.root)
                window.title(name)
                window.bind("<KeyPress-q>", self.stop)
                window.protocol("WM_DELETE_WINDOW", self.stop)
                label = tk.Label(window)
                label.pack()
                self.windows[name] = label
            label = self.windows[name]
            image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            photo = ImageTk.PhotoImage(image, master=self.root)
            label.configure(image=photo)
            label.image = photo  # Keep the Tk image alive between frames.
            self.root.update()
            return self.stopped
        except tk.TclError as exc:
            raise RuntimeError(
                "show=True needs a working Tk display. Use save=True instead."
            ) from exc

    def close(self):
        if self.native:
            import cv2

            for name in self.windows:
                try:
                    cv2.destroyWindow(name)
                except cv2.error:
                    pass  # The user may already have closed this window.
        elif self.root is not None:
            self.root.destroy()
        self.windows.clear()
