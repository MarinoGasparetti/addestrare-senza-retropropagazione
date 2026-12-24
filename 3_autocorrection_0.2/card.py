"""La scheda grafica del corpo, usata per calcolare: la stessa operazione su migliaia di numeri insieme.

Si apre senza schermo, con le sole librerie già presenti sul corpo. Le si danno
piccoli programmi di calcolo e blocchi di numeri che restano là: più i dati
restano sulla scheda e meno ne tornano, più rende.
"""

import ctypes

import numpy as np

COMPUTE, STORAGE, COPY, READ, BARRIER = 0x91B9, 0x90D2, 0x88EA, 0x0001, 0x2000


class Card:
    def __init__(self):
        egl = self.egl = ctypes.CDLL("libEGL.so.1")
        gl = self.gl = ctypes.CDLL("libGLESv2.so.2")
        pointer, integer, size = ctypes.c_void_p, ctypes.c_int, ctypes.c_ssize_t
        egl.eglGetPlatformDisplay.restype = pointer
        egl.eglGetPlatformDisplay.argtypes = [integer, pointer, pointer]
        egl.eglInitialize.argtypes = [pointer, pointer, pointer]
        egl.eglChooseConfig.argtypes = [pointer, pointer, pointer, integer, pointer]
        egl.eglCreateContext.restype = pointer
        egl.eglCreateContext.argtypes = [pointer] * 4
        egl.eglMakeCurrent.argtypes = [pointer] * 4
        gl.glGetString.restype = ctypes.c_char_p
        gl.glBufferData.argtypes = [ctypes.c_uint, size, pointer, ctypes.c_uint]
        gl.glBufferSubData.argtypes = [ctypes.c_uint, size, size, pointer]
        gl.glMapBufferRange.restype = pointer
        gl.glMapBufferRange.argtypes = [ctypes.c_uint, size, size, ctypes.c_uint]
        gl.glGetUniformLocation.argtypes = [ctypes.c_uint, ctypes.c_char_p]
        gl.glUniform1f.argtypes = [ctypes.c_int, ctypes.c_float]

        display = egl.eglGetPlatformDisplay(0x31DD, None, None)  # senza superficie
        if not display or not egl.eglInitialize(display, None, None):
            raise SystemExit("la scheda non si apre senza schermo")
        egl.eglBindAPI(0x30A0)
        config, count = ctypes.c_void_p(), ctypes.c_int()
        egl.eglChooseConfig(display, (ctypes.c_int * 5)(0x3040, 0x0040, 0x3033, 0, 0x3038), ctypes.byref(config), 1,
                            ctypes.byref(count))
        context = egl.eglCreateContext(display, config, None, (ctypes.c_int * 5)(0x3098, 3, 0x30FB, 1, 0x3038))
        if not context or not egl.eglMakeCurrent(display, None, None, context):
            raise SystemExit("la scheda non accetta programmi di calcolo")
        self.name = gl.glGetString(0x1F01).decode()
        self.display, self.context = display, context

    def enter(self):
        """La scheda passa al filo che chiama: un filo alla volta (chi chiama tiene il lucchetto)."""
        if not self.egl.eglMakeCurrent(self.display, None, None, self.context):
            raise SystemExit("la scheda non passa a questo filo")

    def leave(self):
        """Il filo lascia la scheda: un altro la può prendere."""
        self.egl.eglMakeCurrent(self.display, None, None, None)

    def check(self, where):
        error = self.gl.glGetError()
        if error:
            raise SystemExit(f"\nla scheda ha rifiutato ({where}): errore {error:#x}")

    def program(self, source):
        gl = self.gl
        shader = gl.glCreateShader(COMPUTE)
        gl.glShaderSource(shader, 1, (ctypes.c_char_p * 1)(source.encode()), None)
        gl.glCompileShader(shader)
        status = ctypes.c_int()
        gl.glGetShaderiv(shader, 0x8B81, ctypes.byref(status))
        if not status.value:
            log = ctypes.create_string_buffer(4096)
            gl.glGetShaderInfoLog(shader, 4096, None, log)
            raise SystemExit("il programma di calcolo non si compila: " + log.value.decode(errors="replace"))
        program = gl.glCreateProgram()
        gl.glAttachShader(program, shader)
        gl.glLinkProgram(program)
        gl.glGetProgramiv(program, 0x8B82, ctypes.byref(status))
        if not status.value:
            raise SystemExit("il programma di calcolo non si collega")
        return program, {}

    def block(self, count, data=None):
        """Un blocco di memoria sulla scheda per `count` numeri, vuoto o già riempito."""
        gl = self.gl
        name = ctypes.c_uint()
        gl.glGenBuffers(1, ctypes.byref(name))
        gl.glBindBuffer(STORAGE, name.value)
        gl.glBufferData(STORAGE, 4 * count, None, COPY)
        self.check("posto sulla scheda")
        if data is not None:
            self.give(name.value, data)
        return name.value

    def give(self, block, data):
        """Porta dei numeri in un blocco già fatto."""
        gl = self.gl
        data = np.ascontiguousarray(data, np.float32)
        gl.glBindBuffer(STORAGE, block)
        gl.glBufferSubData(STORAGE, 0, data.nbytes, data.ctypes.data_as(ctypes.c_void_p))

    def take(self, block, count, first=0):
        """Riporta `count` numeri da un blocco, a partire dal posto `first`: aspetta che la scheda abbia finito."""
        gl = self.gl
        gl.glBindBuffer(STORAGE, block)
        address = gl.glMapBufferRange(STORAGE, 4 * first, 4 * count, READ)
        if not address:
            raise SystemExit("\nla scheda non ridà i risultati")
        found = np.frombuffer((ctypes.c_float * count).from_address(address), np.float32).copy()
        gl.glUnmapBuffer(STORAGE)
        return found

    def run(self, program, blocks, groups, whole=(), real=(), layers=1):
        """Fa girare un programma su `groups` gruppi di lavoro, ripetuti su `layers` strati (la scheda
        non accetta più di 65.535 gruppi per verso). `blocks` dice quale blocco va a quale attacco;
        `whole` e `real` sono i suoi numeri, interi e con la virgola.
        """
        gl = self.gl
        identity, places = program

        def place(name):
            if name not in places:
                places[name] = gl.glGetUniformLocation(identity, name.encode())
            return places[name]

        gl.glUseProgram(identity)
        for name, value in dict(whole).items():
            gl.glUniform1ui(place(name), value)
        for name, value in dict(real).items():
            gl.glUniform1f(place(name), value)
        for binding, block in blocks.items():
            gl.glBindBufferBase(STORAGE, binding, block)
        gl.glDispatchCompute(groups, layers, 1)
        gl.glMemoryBarrier(BARRIER)

    def flush(self):
        """Fa partire subito il lavoro dato alla scheda, senza aspettarlo."""
        self.gl.glFlush()

    def finish(self):
        self.gl.glFinish()

    def drop(self, blocks):
        for name in blocks:
            self.gl.glDeleteBuffers(1, ctypes.byref(ctypes.c_uint(name)))
