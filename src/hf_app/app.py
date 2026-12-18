import threading
import tkinter as tk
import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from multiprocessing import Lock, Value
from hf_app.controls.control_manager import Control_Manager
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODEL_PATH = PROJECT_ROOT / "models" / "gesture_recognizer.task"
print(MODEL_PATH)

class HandGestureDetector:
    """Encapsulates the gesture recognizer, gesture queue, and border logic."""

    # These constants control the appearance of gesture labels and landmark dots.
    MARGIN = 10
    ROW_SIZE = 10
    FONT_SIZE = 1
    FONT_THICKNESS = 1
    TEXT_COLOR = (255, 0, 0)

    def __init__(self, model_path=None):
        # MediaPipe returns results asynchronously. These attributes let the camera loop
        # safely pair the newest result with the frame that produced it.
        self.latest_result = None
        self.latest_frame_bgr = None
        self.frame_pending = False
        self.pending_frame_bgr = None
        self.pending_timestamp = None
        self.state_lock = Lock()

        # Each hand owns its gesture and border state so two hands do not overwrite one
        # another while the visualizer processes a detection result.
        self.left_hand_state = {"gesture": "Unknown", "active": False}
        self.right_hand_state = {"gesture": "Unknown", "active": False}
        self.left_border_state = {
            "active": False,
            "center": None,
            "radius": 0,
            "outer_center": None,
            "outer_radius": 0,
            "crossed": False,
            "crossing_point": None,
            "crossing_direction": None,
        }
        self.right_border_state = {
            "active": False,
            "center": None,
            "radius": 0,
            "outer_center": None,
            "outer_radius": 0,
            "crossed": False,
            "crossing_point": None,
            "crossing_direction": None,
        }

        # The gesture-monitoring thread sets this flag; the visualizer consumes it on a
        # later frame, where it has the landmarks and image needed to draw the border.
        # Use a shared multiprocessing-backed value so the control helper can update the
        # detector's live flag from the spawned worker process.
        self.activate_border_flag = Value('b', False)
        self.border_active = False
        self.border_center = None
        self.border_radius = 0
        self.border_crossed = False
        self.outer_border_crossed = False
        self.outer_border_center = None
        self.outer_border_radius = 0

        # main window
        self.root = tk.Tk()
        self.root.title("Hand Detection")
        self.root.geometry("960x720")

        # label to display the live stream
        self.video_label = tk.Label(self.root, background="black")
        self.video_label.pack(fill=tk.BOTH, expand=True)

        # mini window variables
        self.mini_window = None
        self.mini_window_label = None
        self.mini_status_lock = threading.Lock()
        self.mini_gesture = "Unknown"
        self.mini_border_drawn = False

        self.base_options = python.BaseOptions(model_asset_path=model_path)
        self.options = vision.GestureRecognizerOptions(
            base_options=self.base_options,
            running_mode=vision.RunningMode.LIVE_STREAM,
            result_callback=self.handle_result,
        )

        self.backend_controls = Control_Manager(self.activate_border_flag, self.state_lock)
        self.backend_controls.start()  # Start the control monitor process to handle gestures and mode switching.

    def clear_border(self, border_state=None):
        """Reset either the shared fallback border or the state belonging to one hand."""
        if border_state is None:
            self.border_active = False
            self.border_center = None
            self.border_radius = 0
            self.border_crossed = False
            self.outer_border_crossed = False
            self.outer_border_center = None
            self.outer_border_radius = 0
            return

        border_state["active"] = False
        border_state["center"] = None
        border_state["radius"] = 0
        border_state["outer_center"] = None
        border_state["outer_radius"] = 0
        border_state["crossed"] = False
        border_state["crossing_point"] = None
        border_state["crossing_direction"] = None

    def draw_border(self, image, top_landmark, bottom_landmark, border_state=None):
        """Draw an inner border and a larger trigger ring around the hand."""
        if border_state is None:
            border_state = {
                "active": False,
                "center": None,
                "radius": 0,
                "outer_center": None,
                "outer_radius": 0,
                "crossed": False,
                "crossing_point": None,
                "crossing_direction": None,
            }

        if image is None or top_landmark is None or bottom_landmark is None:
            return image

        if hasattr(top_landmark, 'x') and hasattr(top_landmark, 'y'):
            top_x, top_y = top_landmark.x, top_landmark.y
        else:
            top_x, top_y = top_landmark

        if hasattr(bottom_landmark, 'x') and hasattr(bottom_landmark, 'y'):
            bottom_x, bottom_y = bottom_landmark.x, bottom_landmark.y
        else:
            bottom_x, bottom_y = bottom_landmark

        dx_px = (bottom_x - top_x) * image.shape[1]
        dy_px = (bottom_y - top_y) * image.shape[0]
        distance_px = np.hypot(dx_px, dy_px)

        center_x = ((top_x + bottom_x) / 2.0) * image.shape[1]
        center_y = ((top_y + bottom_y) / 2.0) * image.shape[0]

        inner_radius = max(25, distance_px * 1.75)
        outer_radius = int(max(25, distance_px * 3))
        center = (int(center_x), int(center_y))

        border_state["center"] = center
        border_state["radius"] = int(inner_radius)
        border_state["outer_center"] = center
        border_state["outer_radius"] = outer_radius
        border_state["active"] = True
        border_state["crossed"] = False
        border_state["crossing_point"] = None
        border_state["crossing_direction"] = None

        self.border_center = border_state["center"]
        self.border_radius = border_state["radius"]
        self.outer_border_center = border_state["outer_center"]
        self.outer_border_radius = border_state["outer_radius"]
        self.border_crossed = border_state["crossed"]
        self.outer_border_crossed = False

        mode = self.backend_controls.active_mode_name()
        border_color = {
            'neutral': (0, 255, 0),
            'cursor': (255, 255, 0),
            'media': (0, 0, 255)
        }.get(mode, (255, 255, 255))

        cv2.circle(image, border_state["center"], border_state["radius"], border_color, 2)
        cv2.circle(image, border_state["outer_center"], border_state["outer_radius"], border_color, 1)

        return image

    def monitor_border(self, hand_landmarks, image_shape=None, border_state=None):
        """Check whether hand landmarks extend outside the inner or outer border."""
        if border_state is None:
            border_state = {
                "active": self.border_active,
                "center": self.border_center,
                "radius": self.border_radius,
                "outer_center": self.outer_border_center,
                "outer_radius": self.outer_border_radius,
                "crossed": self.border_crossed,
                "crossing_point": None,
                "crossing_direction": None,
            }

        check_center = border_state.get("center")
        check_radius = border_state.get("radius")
        check_outer_radius = border_state.get("outer_radius")

        if hand_landmarks is None or check_center is None or check_radius <= 0:
            return False, None

        center_x, center_y = check_center
        width = image_shape[1] if image_shape is not None else 640
        height = image_shape[0] if image_shape is not None else 480

        found_outside_inner = False
        direction = None
        crossing_point = None

        for landmark in hand_landmarks:
            if landmark is None:
                continue

            x = int(landmark.x * width)
            y = int(landmark.y * height)
            distance = np.hypot(x - center_x, y - center_y)

            if distance >= check_radius:
                found_outside_inner = True

                if distance > 0:
                    scale = check_radius / distance
                    crossing_point = (
                        int(center_x + (x - center_x) * scale),
                        int(center_y + (y - center_y) * scale),
                    )
                else:
                    crossing_point = (center_x, center_y)

                delta_x = crossing_point[0] - center_x
                delta_y = center_y - crossing_point[1]
                angle = (np.degrees(np.arctan2(delta_y, delta_x)) + 360) % 360
                direction_names = (
                    "right", "up-right", "up", "up-left",
                    "left", "down-left", "down", "down-right",
                )
                direction = direction_names[int((angle + 22.5) // 45) % 8]

                if check_outer_radius is not None and distance >= check_outer_radius:
                    border_state["crossing_point"] = crossing_point
                    border_state["crossing_direction"] = direction
                    border_state["crossed"] = True
                    border_state["active"] = False
                    self.border_crossed = True
                    self.border_active = False
                    self.outer_border_crossed = True
                    return True, direction

        if found_outside_inner:
            border_state["crossing_point"] = crossing_point
            border_state["crossing_direction"] = direction
            border_state["crossed"] = False
            border_state["active"] = True
            self.border_crossed = False
            self.border_active = True
            self.outer_border_crossed = False
            return False, direction

        border_state["crossed"] = False
        border_state["crossing_point"] = None
        border_state["crossing_direction"] = None
        self.border_crossed = False
        self.outer_border_crossed = False
        return False, None

    def monitor_hand(self, hand_landmarks, image_shape=None, border_state=None):
        """Wrapper used by the visualizer to decide whether the hand crossed the border."""
        crossed, direction = self.monitor_border(hand_landmarks, image_shape, border_state)
        if crossed:
            if border_state is not None:
                self.clear_border(border_state)
                border_state["crossed"] = True

            self.border_active = False
            self.border_center = None
            self.border_radius = 0
            self.outer_border_center = None
            self.outer_border_radius = 0
            self.border_crossed = True
            self.outer_border_crossed = True

            # if hand crosses outer border 
            self.activate_border_flag.value = False
            return True, direction

        # if hand crosses inner border 
        elif direction:
            return False, direction

        if border_state is not None:
            border_state["crossed"] = False
        return False, None

    def visualize(self, image, detection_result) -> np.ndarray:
        """Draw gesture, handedness, and hand landmarks on a BGR image."""
        image = image.copy()
        border_drawn_on_frame = False

        if not hasattr(detection_result, "hand_landmarks"):
            with self.mini_status_lock:
                self.mini_border_drawn = False
            return image

        connections = [
            (0, 1), (1, 2), (2, 3), (3, 4),
            (5, 6), (6, 7), (7, 8),
            (9, 10), (10, 11), (11, 12),
            (13, 14), (14, 15), (15, 16),
            (17, 18), (18, 19), (19, 20),
            (0, 5), (5, 9), (9, 13), (13, 17),
            (0, 17),
        ]

        for hand_index, hand_landmarks in enumerate(detection_result.hand_landmarks):
            if not hand_landmarks:
                continue

            handedness_label = "Unknown"
            if hand_index < len(detection_result.handedness):
                handedness_candidates = detection_result.handedness[hand_index]
                if handedness_candidates:
                    handedness = handedness_candidates[0]
                    handedness_label = f"{handedness.category_name} ({handedness.score:.2f})"

            if handedness_label.lower().startswith("left"):
                hand_state = self.left_hand_state
                border_state = self.left_border_state
            elif handedness_label.lower().startswith("right"):
                hand_state = self.right_hand_state
                border_state = self.right_border_state
            else:
                hand_state = {"gesture": "Unknown", "active": False}
                border_state = None

            for start_idx, end_idx in connections:
                start = hand_landmarks[start_idx]
                end = hand_landmarks[end_idx]
                x1 = int(start.x * image.shape[1])
                y1 = int(start.y * image.shape[0])
                x2 = int(end.x * image.shape[1])
                y2 = int(end.y * image.shape[0])
                cv2.line(image, (x1, y1), (x2, y2), (0, 255, 0), 2)

            for landmark in hand_landmarks:
                x = int(landmark.x * image.shape[1])
                y = int(landmark.y * image.shape[0])
                cv2.circle(image, (x, y), 5, self.TEXT_COLOR, -1)

            if self.activate_border_flag.value:
                if border_state is not None and not border_state["active"]:
                    image = self.draw_border(image, hand_landmarks[5], hand_landmarks[0], border_state)
                    border_drawn_on_frame = True

            possible_crossing_direction = None # store the crossing direction for later
            if border_state is not None and border_state["active"]:
                crossed, crossing_direction = self.monitor_hand(hand_landmarks, image.shape, border_state)
                possible_crossing_direction = crossing_direction
                if crossed:
                    border_drawn_on_frame = True
                    possible_crossing_direction = crossing_direction
                    cv2.circle(image, border_state["center"], border_state["radius"], (0, 0, 255), 2)
                    cv2.circle(image, border_state["outer_center"], border_state["outer_radius"], (0, 0, 255), 1)
                    if border_state["crossing_point"] is not None:
                        cv2.circle(image, border_state["crossing_point"], 7, (255, 0, 255), -1)
                        cv2.putText(image, crossing_direction, border_state["crossing_point"], cv2.FONT_HERSHEY_PLAIN, self.FONT_SIZE, (255, 0, 255), self.FONT_THICKNESS)
                elif border_state["center"] is not None:
                    border_drawn_on_frame = True
                    mode = self.backend_controls.active_mode_name()
                    border_color = {
                        'neutral': (0, 255, 0),
                        'cursor': (255, 255, 0),
                        'media': (0, 0, 255),
                    }.get(mode, (255, 255, 255))
                    cv2.circle(image, border_state["center"], border_state["radius"], border_color, 2)
                    cv2.circle(image, border_state["outer_center"], border_state["outer_radius"], border_color, 1)

            gesture_label = "Unknown"
            if hand_index < len(detection_result.gestures):
                gesture_candidates = detection_result.gestures[hand_index]

                if gesture_candidates:
                    gesture_label = gesture_candidates[0].category_name

                hand_state["gesture"] = gesture_label
                hand_state["active"] = True
                self.backend_controls.submit(gesture_label, possible_crossing_direction, self.border_active)
                
                # Store the gesture for the mini window (thread-safe update from camera thread)
                with self.mini_status_lock:
                    self.mini_gesture = gesture_label

            text_y = 30 + hand_index * 40
            cv2.putText(
                image,
                f"Gesture: {gesture_label}",
                (10, text_y),
                cv2.FONT_HERSHEY_PLAIN,
                self.FONT_SIZE,
                self.TEXT_COLOR,
                self.FONT_THICKNESS,
            )
            cv2.putText(
                image,
                f"Handedness: {handedness_label}",
                (10, text_y + 20),
                cv2.FONT_HERSHEY_PLAIN,
                self.FONT_SIZE,
                self.TEXT_COLOR,
                self.FONT_THICKNESS,
            )

        with self.mini_status_lock:
            self.mini_border_drawn = border_drawn_on_frame

        return image

    def handle_result(self, result, output_image, timestamp):
        """Store the latest detection result and the image that produced it."""
        with self.state_lock:
            if timestamp != self.pending_timestamp:
                return

            self.latest_result = result
            self.latest_frame_bgr = self.pending_frame_bgr
            self.frame_pending = False
            self.pending_frame_bgr = None
            self.pending_timestamp = None

    def run_camera_loop(self):
        """Run the camera worker and display its frames inside a Tk window."""

        stop_event = threading.Event()
        latest_display = {"frame": None}
        display_lock = threading.Lock()
        last_window_state = {"value": None}

        def handle_window_state(state):
            """Call a state handler only when the window enters a new state."""
            if state == last_window_state["value"]:
                return

            last_window_state["value"] = state
            if state == "iconic":
                self.on_window_minimized()

            elif state == "zoomed":
                self.on_window_maximized()

            elif state == "normal":
                self.on_window_restored()

        def on_window_configure(_event):
            """Handle resize and maximize state changes."""
            state = self.root.state()
            handle_window_state(state)

        def on_window_unmap(event):
            """
            handle the window being minimized on platforms using Unmap
            """
            
            if self.root.state() == "iconic":
                handle_window_state("iconic")
                
        def on_window_map(event):
            """
            handle the window being restored after minimization
            """
            
            handle_window_state(self.root.state())

        def update_video():
            with display_lock:
                frame = latest_display["frame"]

            if frame is not None:
                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                height, width = rgb_frame.shape[:2]
                ppm_header = f"P6\n{width} {height}\n255\n".encode("ascii")
                photo = tk.PhotoImage(data=ppm_header + rgb_frame.tobytes(), format="PPM")
                self.video_label.configure(image=photo)
                self.video_label.image = photo

            # Update mini window if it exists
            if self.mini_window is not None and self.mini_window.winfo_exists():
                with self.mini_status_lock:
                    gesture = self.mini_gesture

                color = self.get_mini_window_background_color()

                self.mini_window_label.config(
                    text=f"Gesture: {gesture}",
                    bg=color
                )
                self.mini_window.configure(bg=color)

            if not stop_event.is_set():
                self.root.after(15, update_video)

        def close_window():
            stop_event.set()
            camera_thread.join(timeout=2)
            self.backend_controls.close()
            self.root.destroy()

        self.root.bind("<Configure>", on_window_configure)
        self.root.bind("<Unmap>", on_window_unmap)
        self.root.bind("<Map>", on_window_map)
        self.root.protocol("WM_DELETE_WINDOW", close_window)

        camera_thread = threading.Thread(
            target=self._capture_frames,
            args=(stop_event, latest_display, display_lock),
            daemon=True,
        )
        camera_thread.start()
        self.root.after(0, update_video)
        self.root.mainloop()

    def on_window_maximized(self):
        '''
        destroy the mini window and reset its variables
        '''

        if self.mini_window == None:
            return
        else:

            # reset the class variables for the mini window
            self.mini_window.destroy()
            self.mini_window = None
            self.mini_window_label = None    
            self.mini_window_background = None

    def on_window_minimized(self):
        '''
        create the mini window using class variables
        do nothing if it already exists
        '''

        if self.mini_window != None:
            return
        else:

            # use the class variables to create the mini window
            self.mini_window = tk.Toplevel(self.root)
            self.mini_window.title("Hand Detection")
            self.mini_window.geometry("200x100")
            self.mini_window.attributes("-topmost", True)

            # Get current gesture and mode for initialization
            with self.mini_status_lock:
                gesture = self.mini_gesture
            color = self.get_mini_window_background_color()

            self.mini_window_label = tk.Label(
                self.mini_window,
                text=f"Gesture: {gesture}",
                font=('Arial', 16),
                bg=color,
            )
            self.mini_window_label.pack(pady=20, fill=tk.BOTH, expand=True)
            self.mini_window.configure(bg=color)

            # Close handler to clean up references if user closes the mini window
            def on_mini_window_close():
                self.mini_window.destroy()
                self.mini_window = None
                self.mini_window_label = None

            self.mini_window.protocol("WM_DELETE_WINDOW", on_mini_window_close)

    def get_mini_window_background_color(self):
        '''
        determine the color of the mini window from border rendering on the latest frame
        '''

        with self.mini_status_lock:
            border_drawn = self.mini_border_drawn

        if border_drawn:
            
            if self.backend_controls.active_mode_name() == "neutral":
                return "green"
            elif self.backend_controls.active_mode_name() == "cursor":
                    return 'blue'
            elif self.backend_controls.active_mode_name() == "media":
                return "red"
        else:
            return "white"

    def on_window_restored(self):
        '''
        destroy the mini window if it exists and resset its variables
        '''
        
        if self.mini_window == None:
            return
        else:

            # reset the class variables for the mini window
            self.mini_window.destroy()
            self.mini_window = None
            self.mini_window_label = None    
            self.mini_window_background = None

    def _capture_frames(self, stop_event, latest_display, display_lock):
        """Capture and process frames without blocking Tk's event loop."""
        with vision.GestureRecognizer.create_from_options(self.options) as detector:
            cap = cv2.VideoCapture(0)

            if not cap.isOpened():
                print("Cannot open camera")
                stop_event.set()
                return

            while not stop_event.is_set():
                ret, frame = cap.read()
                if not ret:
                    print("Can't receive frame (stream end?). Exiting ...")
                    break

                frame = cv2.flip(frame, 1)
                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

                frame_timestamp = int(cv2.getTickCount() / cv2.getTickFrequency() * 1000)
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

                with self.state_lock:
                    if not self.frame_pending:
                        self.pending_frame_bgr = frame.copy()
                        self.pending_timestamp = frame_timestamp
                        self.frame_pending = True
                        detector.recognize_async(mp_image, frame_timestamp)

                    current_result = self.latest_result
                    current_frame_bgr = self.latest_frame_bgr

                if current_result is not None and current_frame_bgr is not None:
                    display_frame = self.visualize(current_frame_bgr, current_result)
                else:
                    display_frame = frame

                with display_lock:
                    latest_display["frame"] = display_frame.copy()

            cap.release()
            stop_event.set()

def main():
    detector = HandGestureDetector(str(MODEL_PATH))
    detector.run_camera_loop()


if __name__ == "__main__":
    main()