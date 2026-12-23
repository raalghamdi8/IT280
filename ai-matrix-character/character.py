"""IT280 - a character you can walk, built from Lab 10's cube.

Keyboard -> numbers -> matrices -> picture

    Up / Down      walk forwards / backwards
    Left / Right   turn
    1              swap the order of the body matrix: T * R  or  R * T
    2              connect or disconnect the arms and legs from the body
    M              print the body matrix once
    Space          back to the start
    Esc            quit

Needs the Lab 10 packages: glfw, PyOpenGL, PyGLM, numpy
Written with Claude (Anthropic) for IT280.
"""
import ctypes, math
import glfw, glm, numpy as np
from OpenGL.GL import *

# ---------- 1. Shaders: the same as Lab 10, plus one colour per part (uTint) ----------
VS = """
#version 330 core
layout(location = 0) in vec3 aPos;
layout(location = 1) in vec3 aColor;
uniform mat4 uModel, uView, uProj;
out vec3 vColor;
void main() {
    gl_Position = uProj * uView * uModel * vec4(aPos, 1.0);
    vColor = aColor;
}
"""
FS = """
#version 330 core
in vec3 vColor;
uniform vec3 uTint;
out vec4 FragColor;
void main() { FragColor = vec4(vColor * uTint, 1.0); }
"""

# ---------- 2. One cube. Every part of the character is this cube, moved and stretched ----------
# x, y, z, then a grey level: darker at the bottom so the shape is easy to see
V = np.array([
    -.5, -.5, -.5, .55, .55, .55,   .5, -.5, -.5, .65, .65, .65,
     .5,  .5, -.5, .90, .90, .90,  -.5,  .5, -.5, .80, .80, .80,
    -.5, -.5,  .5, .65, .65, .65,   .5, -.5,  .5, .75, .75, .75,
     .5,  .5,  .5, 1.0, 1.0, 1.0,  -.5,  .5,  .5, .90, .90, .90], dtype=np.float32)
I = np.array([0, 1, 2, 2, 3, 0,  4, 5, 6, 6, 7, 4,  0, 4, 7, 7, 3, 0,
              1, 5, 6, 6, 2, 1,  3, 2, 6, 6, 7, 3,  0, 1, 5, 5, 4, 0], dtype=np.uint32)

X, Y = glm.vec3(1, 0, 0), glm.vec3(0, 1, 0)
ONE = glm.mat4(1)                                   # the identity matrix
WHITE, SKIN, RED, DARK, SAND = (glm.vec3(*c) for c in
    ((.95, .95, .92), (.72, .48, .33), (.75, .15, .13), (.25, .2, .2), (.86, .72, .52)))


# ---------- 3. The numbers that the keyboard changes ----------
class State:
    def __init__(self):
        self.pos = glm.vec3(0, 0, 0)                # where the character stands
        self.angle = 0.0                            # which way he faces, in radians
        self.walk = 0.0                             # how far through the step he is
        self.moving = False


def read_keyboard(win, s, dt):
    """Keys only change numbers. Nothing is drawn here."""
    down = lambda key: glfw.get_key(win, key) == glfw.PRESS
    if down(glfw.KEY_LEFT):  s.angle += 2.0 * dt
    if down(glfw.KEY_RIGHT): s.angle -= 2.0 * dt
    step = (1 if down(glfw.KEY_UP) else 0) - (1 if down(glfw.KEY_DOWN) else 0)
    forward = glm.vec3(math.sin(s.angle), 0, math.cos(s.angle))
    s.pos += forward * (1.5 * step * dt)
    s.moving = step != 0                            # a state machine with two states
    s.walk = s.walk + 7 * step * dt if s.moving else 0.0


# ---------- 4. The numbers become matrices ----------
def body_matrix(s, turn_first=True):
    T = glm.translate(ONE, s.pos)
    R = glm.rotate(ONE, s.angle, Y)
    return T * R if turn_first else R * T           # key 1: try both


def limb(parent, joint, swing, size):
    """Hang a cube from a joint: move to the joint, swing, then drop by half its length."""
    return (parent
            * glm.translate(ONE, joint)
            * glm.rotate(ONE, swing, X)
            * glm.translate(ONE, glm.vec3(0, -size.y / 2, 0))
            * glm.scale(ONE, size))


def character(s, turn_first=True, connected=True):
    """Return a list of (matrix, colour), one for each part."""
    body = body_matrix(s, turn_first)
    parent = body if connected else ONE             # key 2: child = parent * local
    a = 0.6 * math.sin(s.walk)                      # opposite arm and leg swing together
    arm, leg = glm.vec3(.16, .62, .16), glm.vec3(.2, .8, .2)
    box = lambda p, size: body * glm.translate(ONE, p) * glm.scale(ONE, size)
    return [
        (box(glm.vec3(0, 1.15, 0), glm.vec3(.5, .75, .28)), WHITE),        # chest
        (box(glm.vec3(0, 1.72, 0), glm.vec3(.3, .32, .3)), SKIN),          # head
        (box(glm.vec3(0, 1.86, -.02), glm.vec3(.36, .12, .36)), RED),      # head cloth
        (box(glm.vec3(0, 1.70, .17), glm.vec3(.07, .07, .07)), DARK),      # nose: shows the front
        (limb(parent, glm.vec3(.34, 1.50, 0), a, arm), WHITE),
        (limb(parent, glm.vec3(-.34, 1.50, 0), -a, arm), WHITE),
        (limb(parent, glm.vec3(.13, .80, 0), -a, leg), DARK),
        (limb(parent, glm.vec3(-.13, .80, 0), a, leg), DARK),
    ]


def matrix_text(m):
    """GLM stores columns, so m[column][row]. Print it the way we write it on paper."""
    return "\n".join("  [" + " ".join(f"{m[c][r]:7.2f}" for c in range(4)) + " ]" for r in range(4))


# ---------- 5. OpenGL set-up, as in Lab 10 ----------
def compile_program():
    def sh(src, kind):
        s = glCreateShader(kind); glShaderSource(s, src); glCompileShader(s)
        if not glGetShaderiv(s, GL_COMPILE_STATUS): raise RuntimeError(glGetShaderInfoLog(s).decode())
        return s
    p = glCreateProgram()
    glAttachShader(p, sh(VS, GL_VERTEX_SHADER)); glAttachShader(p, sh(FS, GL_FRAGMENT_SHADER))
    glLinkProgram(p)
    if not glGetProgramiv(p, GL_LINK_STATUS): raise RuntimeError(glGetProgramInfoLog(p).decode())
    return p


def make_cube():
    vao = glGenVertexArrays(1); glBindVertexArray(vao)
    vbo = glGenBuffers(1); glBindBuffer(GL_ARRAY_BUFFER, vbo); glBufferData(GL_ARRAY_BUFFER, V.nbytes, V, GL_STATIC_DRAW)
    ebo = glGenBuffers(1); glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, ebo); glBufferData(GL_ELEMENT_ARRAY_BUFFER, I.nbytes, I, GL_STATIC_DRAW)
    glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, 24, ctypes.c_void_p(0)); glEnableVertexAttribArray(0)
    glVertexAttribPointer(1, 3, GL_FLOAT, GL_FALSE, 24, ctypes.c_void_p(12)); glEnableVertexAttribArray(1)
    return vao


# ground tiles, so that you can see him move; the red tile is the world origin
FLOOR = [(glm.translate(ONE, glm.vec3(i, -.03, j)) * glm.scale(ONE, glm.vec3(.96, .05, .96)),
          RED if i == j == 0 else SAND) for i in range(-5, 6) for j in range(-5, 6)]


def draw(prog, loc, vao, size, parts):
    w, h = size
    glViewport(0, 0, w, h)
    glClearColor(.66, .77, .88, 1); glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT)
    view = glm.lookAt(glm.vec3(4, 4.5, 8), glm.vec3(0, .6, 0), Y)
    proj = glm.perspective(glm.radians(45), w / max(h, 1), .1, 100)
    glUseProgram(prog); glBindVertexArray(vao)
    glUniformMatrix4fv(loc["uView"], 1, GL_FALSE, glm.value_ptr(view))
    glUniformMatrix4fv(loc["uProj"], 1, GL_FALSE, glm.value_ptr(proj))
    for model, tint in FLOOR + parts:               # one cube, drawn once per matrix
        glUniformMatrix4fv(loc["uModel"], 1, GL_FALSE, glm.value_ptr(model))
        glUniform3f(loc["uTint"], tint.x, tint.y, tint.z)
        glDrawElements(GL_TRIANGLES, len(I), GL_UNSIGNED_INT, None)


def main():
    if not glfw.init(): raise RuntimeError("GLFW could not start")
    glfw.window_hint(glfw.CONTEXT_VERSION_MAJOR, 3); glfw.window_hint(glfw.CONTEXT_VERSION_MINOR, 3)
    glfw.window_hint(glfw.OPENGL_PROFILE, glfw.OPENGL_CORE_PROFILE)
    glfw.window_hint(glfw.OPENGL_FORWARD_COMPAT, True)          # needed on macOS
    win = glfw.create_window(960, 600, "IT280 character", None, None)
    if not win: glfw.terminate(); raise RuntimeError("This computer could not open an OpenGL 3.3 window")
    glfw.make_context_current(win); glfw.swap_interval(1)
    prog, vao = compile_program(), make_cube()
    glEnable(GL_DEPTH_TEST)
    loc = {n: glGetUniformLocation(prog, n) for n in ("uModel", "uView", "uProj", "uTint")}

    s, option = State(), {"turn_first": True, "connected": True}

    def show():
        print(f"\nBody matrix = {'T * R' if option['turn_first'] else 'R * T'}")
        print(matrix_text(body_matrix(s, option["turn_first"])))

    def on_key(win, key, code, action, mods):       # keys that act once per press
        if action != glfw.PRESS: return
        if key == glfw.KEY_ESCAPE: glfw.set_window_should_close(win, True)
        if key == glfw.KEY_1: option["turn_first"] = not option["turn_first"]; show()
        if key == glfw.KEY_2: option["connected"] = not option["connected"]
        if key == glfw.KEY_M: show()
        if key == glfw.KEY_SPACE: s.__init__(); show()
    glfw.set_key_callback(win, on_key)

    print(__doc__); show()
    last, printed, before = glfw.get_time(), 0.0, (0, 0, 0, 0)
    while not glfw.window_should_close(win):
        now = glfw.get_time(); dt = min(now - last, .05); last = now
        read_keyboard(win, s, dt)                                       # keys    -> numbers
        parts = character(s, **option)                                  # numbers -> matrices
        draw(prog, loc, vao, glfw.get_framebuffer_size(win), parts)     # matrices -> picture
        here = (s.pos.x, s.pos.y, s.pos.z, s.angle)
        if here != before and now - printed > .5: show(); printed, before = now, here
        glfw.swap_buffers(win); glfw.poll_events()
    glfw.terminate()


if __name__ == "__main__":
    main()
