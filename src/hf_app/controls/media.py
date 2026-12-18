from pynput import keyboard
from .control_helper import ControlHelper

class MediaMode(ControlHelper):

    def __init__(self, target_flag=None, lock=None, target_queue=None):
        super().__init__(target_flag, lock, target_queue)

        self.last_message = None, None
        self.last_sequence = None # to prevent continous function calls (specifically for click functions)

        self.a = None
        self.b = None
        self.curr_media_sequence = [None, None]
        self.media_gesture_sequence_mappings = {
            (('Open_Palm', None), ('Closed_Fist', None)) : self.activate_border
        }

        self.media_state_mapping = {
            (("Pointing_Up", None), ("Pointing_Up", "left")): self.previous_track,
            (("Pointing_Up", None), ("Pointing_Up", "right")): self.next_track,
            (("Pointing_Up", None), ("Open_Palm", None)): self.play_pause,
            (("Pointing_Up", None), ("Pointing_Up", "down")): self.activate_neutral_control_mode,
        }
        self.reset_sequence()

    def reset_sequence(self):
        """
        Clear media gesture history
        """
        self.last_message = (None, None)
        self.last_sequence = None
        self.a = None
        self.b = None
        self.curr_media_sequence[:] = [None, None]

    def media_consumer(self, gesture, direction=None, border_flag=False):
            '''
            process incoming data and take action if a gesture sequence is complete
            ''' 
    
            if gesture in (None, 'None'):
                return None
    
            # if the cursor flag is false, then check if the gesture sequence is able to flip it
            if border_flag is False:
                # update the gesture chain as long as its fresh data
                if self.last_message != (gesture, direction):
                    self.update_media_sequence(gesture, direction)
                    self.last_message = gesture, direction
                    print('updated media sequence:', self.curr_media_sequence)
    
                    # check if cursor sequence is complete
                    action = self.check_mapping(self.curr_media_sequence, self.media_gesture_sequence_mappings)
                    if action is not None:
                        action()
            else:
                if gesture == "Closed_Fist" and direction in ('up', 'down'):
                    # volume controls can be held
                    if direction == 'up':
                        self.volume_up()
                    else:
                        self.volume_down()
            
                # update the gesture chain as long as its fresh data, then check the mapping
                if self.last_message != (gesture, direction):
                    self.update_media_sequence(gesture, direction)
                    self.last_message = gesture, direction
                    print('updated media sequence:', self.curr_media_sequence)

                # confirm that the new sequence is fresh
                if self.curr_media_sequence != self.last_sequence:
                    sequence = list(self.curr_media_sequence)
                    self.last_sequence = sequence

                    action = self.check_mapping(sequence, self.media_state_mapping)
                    if action is not None:
                        action()

    def update_media_sequence(self, new_val, new_direction=None):
        """
        Shift the existing gestures
        """

        self.a = self.b
        self.b = (new_val, new_direction)
        self.curr_media_sequence[:] = [self.a, self.b]

    def _tap(self, key):
        controller = keyboard.Controller()
        controller.press(key)
        controller.release(key)

    def play_pause(self):
        self._tap(keyboard.Key.media_play_pause)

    def next_track(self):
        self._tap(keyboard.Key.media_next)

    def previous_track(self):
        self._tap(keyboard.Key.media_previous)

    def volume_up(self):
        self._tap(keyboard.Key.media_volume_up)

    def volume_down(self):
        self._tap(keyboard.Key.media_volume_down)
