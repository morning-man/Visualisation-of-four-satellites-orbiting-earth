import numpy as np
import moderngl
import pygame
from pyrr import Matrix44, Vector3
import os

pygame.init()
SCREEN_WIDTH, SCREEN_HEIGHT = 1024, 768
screen = pygame.display.set_mode((SCREEN_WIDTH, SCREEN_HEIGHT), pygame.OPENGL | pygame.DOUBLEBUF)
ctx = moderngl.create_context()

prog = ctx.program(
    vertex_shader='''
        #version 330
        uniform mat4 mvp;
        in vec3 in_vert;
        in vec2 in_texcoord;
        out vec2 v_texcoord;
        void main() {
            gl_Position = mvp * vec4(in_vert, 1.0);
            v_texcoord = in_texcoord;
        }
    ''',
    fragment_shader='''
        #version 330
        uniform sampler2D Texture;
        uniform vec4 color;
        uniform bool use_texture;
        in vec2 v_texcoord;
        out vec4 f_color;
        void main() {
            if (use_texture) f_color = texture(Texture, v_texcoord);
            else f_color = color;
        }
    '''
)

text_prog = ctx.program(
    vertex_shader='''
        #version 330
        uniform mat4 mvp;
        in vec2 in_pos;
        in vec2 in_uv;
        out vec2 v_uv;
        void main() {
            v_uv = in_uv;
            gl_Position = mvp * vec4(in_pos, 0.0, 1.0);
        }
    ''',
    fragment_shader='''
        #version 330
        uniform sampler2D tex;
        in vec2 v_uv;
        out vec4 f_color;
        void main() {
            vec4 c = texture(tex, v_uv);
            if (c.a < 0.1) discard; // Voorkom witte randjes
            f_color = c;
        }
    '''
)

bg_prog = ctx.program(
    vertex_shader='''
        #version 330
        in vec2 in_pos;
        out vec2 v_uv;
        void main() {
            v_uv = (in_pos + 1.0) * 0.5;
            gl_Position = vec4(in_pos, 0.0, 1.0);
        }
    ''',
    fragment_shader='''
        #version 330
        uniform sampler2D tex;
        in vec2 v_uv;
        out vec4 f_color;
        void main() {
            f_color = texture(tex, v_uv);
        }
    '''
)


def create_sphere(radius=1.0, rings=30, sectors=30):
    verts, uvs = [], []
    for r in range(rings + 1):
        phi = np.pi * r / rings
        for s in range(sectors + 1):
            theta = 2 * np.pi * s / sectors
            verts.append([radius * np.sin(phi) * np.cos(theta), radius * np.cos(phi), radius * np.sin(phi) * np.sin(theta)])
            uvs.append([1.0 - s / sectors, 1.0 - r / rings])
    indices = []
    for r in range(rings):
        for s in range(sectors):
            cur, nxt = r * (sectors + 1) + s, (r + 1) * (sectors + 1) + s
            indices.extend([cur, nxt, cur + 1, nxt, nxt + 1, cur + 1])
    return ctx.vertex_array(prog, [(ctx.buffer(np.array(verts, 'f4')), '3f', 'in_vert'), (ctx.buffer(np.array(uvs, 'f4')), '2f', 'in_texcoord')], ctx.buffer(np.array(indices, 'i4')))

def create_orbit_vbo(radius, segments=100):
    angles = np.linspace(0, 2 * np.pi, segments)
    return ctx.buffer(np.stack([np.cos(angles) * radius, np.zeros(segments), np.sin(angles) * radius], axis=1).astype('f4'))

pygame.font.init()
font = pygame.font.SysFont('Arial', 18)

def draw_text(text, x, y):
    surf = font.render(text, True, (255, 255, 255))
    surf = pygame.transform.flip(surf, False, True) 
    
    w, h = surf.get_size()
    tex = ctx.texture((w, h), 4, pygame.image.tostring(surf, "RGBA", False))
    
    ctx.enable(moderngl.BLEND)
    ctx.blend_func = moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA
    
    ortho = Matrix44.orthogonal_projection(0, SCREEN_WIDTH, SCREEN_HEIGHT, 0, -1, 1)
    model = Matrix44.from_translation((x, y, 0)) * Matrix44.from_scale((w, h, 1))
    text_prog['mvp'].write((ortho * model).astype('f4'))
    
    tex.use(0)
    text_prog['tex'].value = 0
    quad_vao.render()
    tex.release()
    ctx.disable(moderngl.BLEND)


def world_to_screen(world_pos, view_matrix, proj_matrix, cam_pos):
    L, D = -np.array(cam_pos), np.array(world_pos) - np.array(cam_pos)
    dist = np.linalg.norm(D)
    D /= dist
    tca = np.dot(L, D)
    if tca > 0:
        d2 = np.dot(L, L) - tca * tca
        if d2 < 0.95: 
            if (tca - np.sqrt(1.0 - d2)) < dist: return None

    mvp = proj_matrix * view_matrix
    clip = np.array(mvp, dtype='f4').T @ np.array([world_pos[0], world_pos[1], world_pos[2], 1.0], dtype='f4')
    if clip[3] <= 0: return None
    ndc = clip[:3] / clip[3]
    if any(abs(ndc[:2]) > 1): return None
    return int((ndc[0] + 1.0) * SCREEN_WIDTH / 2.0), int((1.0 - ndc[1]) * SCREEN_HEIGHT / 2.0)

base_path = os.path.dirname(os.path.abspath(__file__))

quad_vao = ctx.vertex_array(text_prog, [(ctx.buffer(np.array([0,0,0,1, 1,0,1,1, 1,1,1,0, 0,1,0,0], 'f4')), '2f 2f', 'in_pos', 'in_uv')], ctx.buffer(np.array([0,1,2,0,2,3], 'i4')))

bg_vao = ctx.vertex_array(
    bg_prog,
    [(ctx.buffer(np.array([
        -1, -1,
         1, -1,
         1,  1,
        -1,  1
    ], dtype='f4')), '2f', 'in_pos')],
    ctx.buffer(np.array([0,1,2, 0,2,3], dtype='i4'))
)

try:
    bg_img = pygame.image.load(os.path.join(base_path, 'sterrenhemel.jpg')).convert()
    bg_tex = ctx.texture(bg_img.get_size(), 3, pygame.image.tostring(bg_img, "RGB", True))
except:
    bg_tex = ctx.texture((2,2), 3, b'\x00\x00\x00' * 4)



try:
    img = pygame.image.load(os.path.join(base_path, 'earthAA.jpeg')).convert_alpha()
    earth_tex = ctx.texture(img.get_size(), 4, pygame.image.tostring(img, "RGBA", True))
except: earth_tex = ctx.texture((2,2), 4, b'\xff\xff\xff\xff'*4)

earth_mesh = create_sphere(1.0)
geo_orbit_vbo, polar_orbit_vbo = create_orbit_vbo(3.0), create_orbit_vbo(1.5)
names, colors = ["Ororatech", "Planetscope", "ICEYE"], [(1,0.2,0.2,1), (0.2,1,0.2,1), (0.2,0.6,1,1)]
angle, clock = 0, pygame.time.Clock()

while True:
    ctx.clear(0.0, 0.0, 0.0, 1.0)

    
    ctx.disable(moderngl.DEPTH_TEST)
    ctx.depth_mask = False     
    bg_tex.use(0)
    bg_prog['tex'].value = 0
    bg_vao.render()
    ctx.depth_mask = True      
    ctx.enable(moderngl.DEPTH_TEST)

    
    
    ctx.enable(moderngl.DEPTH_TEST)
    if any(e.type == pygame.QUIT for e in pygame.event.get()): break

    cam_pos = (5, 3, 5)
    proj, view = Matrix44.perspective_projection(45.0, SCREEN_WIDTH/SCREEN_HEIGHT, 0.1, 100.0), Matrix44.look_at(cam_pos, (0,0,0), (0,1,0))
    
    prog['use_texture'].value = True
    earth_tex.use(0); prog['Texture'].value = 0
    prog['mvp'].write((proj * view * Matrix44.from_y_rotation(-angle*0.5)).astype('f4'))
    earth_mesh.render()

    prog['use_texture'].value = False
    prog['color'].value = (0.3, 0.3, 0.3, 1.0)
    prog['mvp'].write((proj * view).astype('f4'))
    ctx.simple_vertex_array(prog, geo_orbit_vbo, 'in_vert').render(moderngl.LINE_LOOP)
    
    sat_pos = [np.cos(angle)*-3.0, 0, np.sin(angle)*3.0]
    prog['color'].value = (1, 1, 1, 1)
    prog['mvp'].write((proj * view * Matrix44.from_translation(sat_pos)).astype('f4'))
    ctx.point_size = 10
    ctx.simple_vertex_array(prog, ctx.buffer(np.array([0,0,0], 'f4')), 'in_vert').render(moderngl.POINTS)
    
    scr = world_to_screen(sat_pos, view, proj, cam_pos)
    if scr: draw_text("Himawari - geostationairy", scr[0], scr[1])

    for i, name in enumerate(names):
        m_orb = Matrix44.from_y_rotation(i * (2*np.pi/3)) * Matrix44.from_x_rotation(np.pi/2)
        s_ang = angle + (i * 1.5)
        local_p = [np.cos(s_ang)*1.5, 0, np.sin(s_ang)*1.5]
        m_sat = m_orb * Matrix44.from_translation(local_p)
        
        prog['color'].value = colors[i]
        prog['mvp'].write((proj * view * m_orb).astype('f4'))
        ctx.simple_vertex_array(prog, polar_orbit_vbo, 'in_vert').render(moderngl.LINE_LOOP)
        
        prog['mvp'].write((proj * view * m_sat).astype('f4'))
        ctx.simple_vertex_array(prog, ctx.buffer(np.array([0,0,0], 'f4')), 'in_vert').render(moderngl.POINTS)
        
        w_pos = [m_sat[3][0], m_sat[3][1], m_sat[3][2]]
        scr = world_to_screen(w_pos, view, proj, cam_pos)
        if scr: draw_text(name, scr[0], scr[1])

    pygame.display.flip(); angle += 0.01; clock.tick(60)
pygame.quit()
