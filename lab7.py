import math
import tkinter as tk
import numpy as np
from tkinter import filedialog, messagebox


# ========== Классы из lab6.py ==========

class Point3D:
    def __init__(self, x, y, z):
        self.x = x
        self.y = y
        self.z = z
    
    def to_array(self):
        return np.array([self.x, self.y, self.z])
    
    def __getitem__(self, index):
        return [self.x, self.y, self.z][index]


class Face:
    def __init__(self, vertex_indices):
        self.vertex_indices = vertex_indices


class Camera:
    def __init__(self, position, look_at, up_vector):
        self.position = np.array(position)
        self.look_at = np.array(look_at)
        self.up_vector = np.array(up_vector)

    def get_view_matrix(self):
        z_axis = self.position - self.look_at
        z_axis = z_axis / np.linalg.norm(z_axis)

        x_axis = np.cross(self.up_vector, z_axis)
        x_axis = x_axis / np.linalg.norm(x_axis)

        y_axis = np.cross(z_axis, x_axis)

        rotation_matrix = np.array([x_axis, y_axis, z_axis])
        translation_vector = -np.dot(rotation_matrix, self.position)

        return np.vstack(
            [np.column_stack([rotation_matrix, translation_vector]), [0, 0, 0, 1]]
        )


class Polyhedron3D:
    def __init__(self, vertices, edges, faces=None):
        self.vertices = vertices
        self.edges = edges
        self.faces = faces if faces is not None else []

    def project_perspective(self, point, view_matrix, projection_matrix):
        x, y, z = point
        point_4d = np.array([x, y, z, 1])
        transformed = np.dot(projection_matrix @ view_matrix, point_4d)
        if transformed[3] != 0:
            return transformed[0] / transformed[3], transformed[1] / transformed[3]
        else:
            return transformed[0], transformed[1]

    def project_axonometric(self, point, view_matrix):
        x, y, z = point
        point_4d = np.array([x, y, z, 1])
        transformed = np.dot(view_matrix, point_4d)
        return transformed[0], transformed[1]

    def translate(self, tx, ty, tz):
        translation_matrix = np.array(
            [[1, 0, 0, tx], [0, 1, 0, ty], [0, 0, 1, tz], [0, 0, 0, 1]]
        )
        vertices_array = np.array([[v.x, v.y, v.z] for v in self.vertices])
        transformed_vertices = np.dot(
            np.c_[vertices_array, np.ones(len(vertices_array))], translation_matrix.T
        )[:, :3]
        for i, vertex in enumerate(self.vertices):
            vertex.x, vertex.y, vertex.z = transformed_vertices[i]

    def scale(self, sx, sy, sz):
        vertices_array = np.array([[v.x, v.y, v.z] for v in self.vertices])
        centroid = np.mean(vertices_array, axis=0)
        scaling_matrix = np.array(
            [[sx, 0, 0, 0], [0, sy, 0, 0], [0, 0, sz, 0], [0, 0, 0, 1]]
        )
        self.translate(-centroid[0], -centroid[1], -centroid[2])
        vertices_array = np.array([[v.x, v.y, v.z] for v in self.vertices])
        transformed_vertices = np.dot(
            np.c_[vertices_array, np.ones(len(vertices_array))], scaling_matrix.T
        )[:, :3]
        for i, vertex in enumerate(self.vertices):
            vertex.x, vertex.y, vertex.z = transformed_vertices[i]
        self.translate(centroid[0], centroid[1], centroid[2])

    def rotate(self, angle, axis):
        axis = axis / np.linalg.norm(axis)
        cos_angle = np.cos(angle)
        sin_angle = np.sin(angle)
        ux, uy, uz = axis
        rotation_matrix = np.array(
            [
                [
                    cos_angle + ux**2 * (1 - cos_angle),
                    ux * uy * (1 - cos_angle) - uz * sin_angle,
                    ux * uz * (1 - cos_angle) + uy * sin_angle,
                ],
                [
                    uy * ux * (1 - cos_angle) + uz * sin_angle,
                    cos_angle + uy**2 * (1 - cos_angle),
                    uy * uz * (1 - cos_angle) - ux * sin_angle,
                ],
                [
                    uz * ux * (1 - cos_angle) - uy * sin_angle,
                    uz * uy * (1 - cos_angle) + ux * sin_angle,
                    cos_angle + uz**2 * (1 - cos_angle),
                ],
            ]
        )
        vertices_array = np.array([[v.x, v.y, v.z] for v in self.vertices])
        transformed_vertices = np.dot(vertices_array, rotation_matrix.T)
        for i, vertex in enumerate(self.vertices):
            vertex.x, vertex.y, vertex.z = transformed_vertices[i]

    def rotate_around_axis_through_center(self, angle, axis_direction):
        vertices_array = np.array([[v.x, v.y, v.z] for v in self.vertices])
        centroid = np.mean(vertices_array, axis=0)
        axis = np.array(axis_direction)
        axis = axis / np.linalg.norm(axis)
        self.translate(-centroid[0], -centroid[1], -centroid[2])
        self.rotate(angle, axis)
        self.translate(centroid[0], centroid[1], centroid[2])

    def reflect(self, plane_normal, point_on_plane):
        normal = plane_normal / np.linalg.norm(plane_normal)
        d = -np.dot(normal, point_on_plane)
        reflection_matrix = np.array(
            [
                [
                    1 - 2 * normal[0] ** 2,
                    -2 * normal[0] * normal[1],
                    -2 * normal[0] * normal[2],
                    -2 * normal[0] * d,
                ],
                [
                    -2 * normal[1] * normal[0],
                    1 - 2 * normal[1] ** 2,
                    -2 * normal[1] * normal[2],
                    -2 * normal[1] * d,
                ],
                [
                    -2 * normal[2] * normal[0],
                    -2 * normal[2] * normal[1],
                    1 - 2 * normal[2] ** 2,
                    -2 * normal[2] * d,
                ],
                [0, 0, 0, 1],
            ]
        )
        vertices_array = np.array([[v.x, v.y, v.z] for v in self.vertices])
        transformed_vertices = np.dot(
            np.c_[vertices_array, np.ones(len(vertices_array))], reflection_matrix.T
        )[:, :3]
        for i, vertex in enumerate(self.vertices):
            vertex.x, vertex.y, vertex.z = transformed_vertices[i]

    def rotate_around_line(self, point1, point2, angle):
        direction = point2 - point1
        axis = direction / np.linalg.norm(direction)
        self.translate(-point1[0], -point1[1], -point1[2])
        self.rotate(angle, axis)
        self.translate(point1[0], point1[1], point1[2])


class PolyhedronDrawer:
    def __init__(self, canvas, polyhedron, projection_matrix, view_matrix, projection_type):
        self.canvas = canvas
        self.polyhedron = polyhedron
        self.projection_matrix = projection_matrix
        self.view_matrix = view_matrix
        self.projection_type = projection_type
        self.center_x = 200
        self.center_y = 200

    def draw(self):
        self.canvas.delete("all")
        for start, end in self.polyhedron.edges:
            vertex_start = self.polyhedron.vertices[start]
            vertex_end = self.polyhedron.vertices[end]
            
            if self.projection_type == "perspective":
                x1, y1 = self.polyhedron.project_perspective(
                    [vertex_start.x, vertex_start.y, vertex_start.z],
                    self.view_matrix, self.projection_matrix
                )
                x2, y2 = self.polyhedron.project_perspective(
                    [vertex_end.x, vertex_end.y, vertex_end.z],
                    self.view_matrix, self.projection_matrix
                )
            else:
                x1, y1 = self.polyhedron.project_axonometric(
                    [vertex_start.x, vertex_start.y, vertex_start.z],
                    self.view_matrix
                )
                x2, y2 = self.polyhedron.project_axonometric(
                    [vertex_end.x, vertex_end.y, vertex_end.z],
                    self.view_matrix
                )
            scale = 80
            self.canvas.create_line(
                self.center_x + x1 * scale,
                self.center_y - y1 * scale,
                self.center_x + x2 * scale,
                self.center_y - y2 * scale,
                width=2
            )


# ========== Функции для работы с многогранниками ==========

def get_polyhedron(name):
    if name == "tetrahedron":
        vertices = [Point3D(1, 1, 1), Point3D(-1, -1, 1), Point3D(-1, 1, -1), Point3D(1, -1, -1)]
        edges = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]
        faces = [Face([0, 1, 2]), Face([0, 1, 3]), Face([0, 2, 3]), Face([1, 2, 3])]
    elif name == "cube":
        vertices = [
            Point3D(1, 1, 1), Point3D(-1, 1, 1), Point3D(-1, -1, 1), Point3D(1, -1, 1),
            Point3D(1, 1, -1), Point3D(-1, 1, -1), Point3D(-1, -1, -1), Point3D(1, -1, -1)
        ]
        edges = [
            (0, 1), (1, 2), (2, 3), (3, 0),
            (4, 5), (5, 6), (6, 7), (7, 4),
            (0, 4), (1, 5), (2, 6), (3, 7),
        ]
        faces = [
            Face([0, 1, 2, 3]),
            Face([4, 5, 6, 7]),
            Face([0, 1, 5, 4]),
            Face([2, 3, 7, 6]),
            Face([0, 3, 7, 4]),
            Face([1, 2, 6, 5]),
        ]
    elif name == "octahedron":
        vertices = [
            Point3D(1, 0, 0), Point3D(-1, 0, 0), Point3D(0, 1, 0), 
            Point3D(0, -1, 0), Point3D(0, 0, 1), Point3D(0, 0, -1)
        ]
        edges = [
            (0, 2), (0, 3), (0, 4), (0, 5),
            (1, 2), (1, 3), (1, 4), (1, 5),
            (2, 4), (2, 5), (3, 4), (3, 5),
        ]
        faces = [
            Face([0, 2, 4]), Face([0, 3, 4]), Face([0, 2, 5]), Face([0, 3, 5]),
            Face([1, 2, 4]), Face([1, 3, 4]), Face([1, 2, 5]), Face([1, 3, 5]),
        ]
    else:
        vertices = []
        edges = []
        faces = []

    return Polyhedron3D(vertices, edges, faces)


def get_perspective_projection_matrix(fov=90, aspect_ratio=1, near=0.1, far=1000):
    fov_rad = np.radians(fov)
    tan_half_fov = np.tan(fov_rad / 2)
    projection_matrix = np.array(
        [
            [1 / (aspect_ratio * tan_half_fov), 0, 0, 0],
            [0, 1 / tan_half_fov, 0, 0],
            [0, 0, -(far + near) / (far - near), -1],
            [0, 0, -(2 * far * near) / (far - near), 0],
        ]
    )
    return projection_matrix


def get_axonometric_projection_matrix():
    angle_y = np.radians(45)
    Ry = np.array([
        [np.cos(angle_y), 0, np.sin(angle_y), 0],
        [0, 1, 0, 0],
        [-np.sin(angle_y), 0, np.cos(angle_y), 0],
        [0, 0, 0, 1]
    ])
    angle_x = np.radians(35.264)
    Rx = np.array([
        [1, 0, 0, 0],
        [0, np.cos(angle_x), -np.sin(angle_x), 0],
        [0, np.sin(angle_x), np.cos(angle_x), 0],
        [0, 0, 0, 1]
    ])
    rotation_matrix = Rx @ Ry
    ortho_matrix = np.array([
        [1, 0, 0, 0],
        [0, 1, 0, 0],
        [0, 0, 0, 0],
        [0, 0, 0, 1]
    ])
    return ortho_matrix @ rotation_matrix


def get_projection_matrix(projection_type):
    if projection_type == "perspective":
        return get_perspective_projection_matrix()
    else:
        return get_axonometric_projection_matrix()


# ========== Функции для работы с OBJ файлами ==========

def load_from_obj(filepath):
    vertices = []
    faces = []
    edges = set()

    with open(filepath, "r") as file:
        for line in file:
            parts = line.strip().split()
            if not parts:
                continue
            if parts[0] == "v":
                vertices.append(Point3D(*map(float, parts[1:4])))
            elif parts[0] == "f":
                face = [int(idx.split("/")[0]) - 1 for idx in parts[1:]]
                faces.append(Face(face))
                for i in range(len(face)):
                    edges.add((face[i], face[(i + 1) % len(face)]))

    # Если рёбер нет, но есть грани, используем их для создания рёбер
    if not edges and faces:
        for face in faces:
            indices = face.vertex_indices
            for i in range(len(indices)):
                edges.add((indices[i], indices[(i + 1) % len(indices)]))

    return Polyhedron3D(vertices, list(edges), faces)


def save_to_obj(polyhedron, filepath):
    with open(filepath, "w") as file:
        for vertex in polyhedron.vertices:
            file.write(f"v {vertex.x} {vertex.y} {vertex.z}\n")
        for edge in polyhedron.edges:
            file.write(f"l {edge[0] + 1} {edge[1] + 1}\n")
        for face in polyhedron.faces:
            indices = [str(idx + 1) for idx in face.vertex_indices]
            file.write(f"f {' '.join(indices)}\n")


# ========== Основной класс окна ==========

class MainWindow:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("Lab7 - 3D Modeling")
        self.canvas = None
        self.camera = None
        self.drawer = None

        self.view_matrix = None
        self.polyhedron = None
        self.projection_matrix = None

        self.camera_position = [5, 5, 6]
        self.camera_look_at = [0, 0, 0]
        self.camera_up_vector = [0, 0, 1]

        self.polyhedron_name = "cube"
        self.polyhedrons_names = ["cube", "tetrahedron", "octahedron"]

        self.projection_type = "perspective"
        self.projection_types = ["perspective", "axonometric"]

        # ========== ВСЕ ВИДЖЕТЫ ИЗ lab6.py ==========
        row_count = 0

        ### Camera position ###
        self.change_camera_pos_label = tk.Label(self.root, text="Camera position:")
        self.change_camera_pos_label.grid(row=row_count, column=0)

        self.x_plus_button = tk.Button(
            self.root, text="   x+   ", command=lambda: self.change_camera_pos("x+")
        )
        self.x_plus_button.grid(row=row_count, column=1)

        self.x_minus_button = tk.Button(
            self.root, text="   x-   ", command=lambda: self.change_camera_pos("x-")
        )
        self.x_minus_button.grid(row=row_count, column=2)

        self.y_plus_button = tk.Button(
            self.root, text="   y+   ", command=lambda: self.change_camera_pos("y+")
        )
        self.y_plus_button.grid(row=row_count, column=3)

        self.y_minus_button = tk.Button(
            self.root, text="   y-   ", command=lambda: self.change_camera_pos("y-")
        )
        self.y_minus_button.grid(row=row_count, column=4)

        self.z_plus_button = tk.Button(
            self.root, text="   z+   ", command=lambda: self.change_camera_pos("z+")
        )
        self.z_plus_button.grid(row=row_count, column=5)

        self.z_minus_button = tk.Button(
            self.root, text="   z-   ", command=lambda: self.change_camera_pos("z-")
        )
        self.z_minus_button.grid(row=row_count, column=6)

        ### Camera Look ###
        row_count += 1

        self.change_look_at_label = tk.Label(self.root, text="Camera look_at:")
        self.change_look_at_label.grid(row=row_count, column=0)

        self.look_at_x_plus_button = tk.Button(
            self.root, text="   x+   ", command=lambda: self.change_look_at("x+")
        )
        self.look_at_x_plus_button.grid(row=row_count, column=1)

        self.look_at_x_minus_button = tk.Button(
            self.root, text="   x-   ", command=lambda: self.change_look_at("x-")
        )
        self.look_at_x_minus_button.grid(row=row_count, column=2)

        self.look_at_y_plus_button = tk.Button(
            self.root, text="   y+   ", command=lambda: self.change_look_at("y+")
        )
        self.look_at_y_plus_button.grid(row=row_count, column=3)

        self.look_at_y_minus_button = tk.Button(
            self.root, text="   y-   ", command=lambda: self.change_look_at("y-")
        )
        self.look_at_y_minus_button.grid(row=row_count, column=4)

        self.look_at_z_plus_button = tk.Button(
            self.root, text="   z+   ", command=lambda: self.change_look_at("z+")
        )
        self.look_at_z_plus_button.grid(row=row_count, column=5)

        self.look_at_z_minus_button = tk.Button(
            self.root, text="   z-   ", command=lambda: self.change_look_at("z-")
        )
        self.look_at_z_minus_button.grid(row=row_count, column=6)

        ### Translation ###
        row_count += 1

        self.translation_label = tk.Label(self.root, text="Translation:")
        self.translation_label.grid(row=row_count, column=0)

        self.translation_x_plus_button = tk.Button(
            self.root,
            text="   x+   ",
            command=lambda: self.translate_polyhedron(1, 0, 0),
        )
        self.translation_x_plus_button.grid(row=row_count, column=1)

        self.translation_x_minus_button = tk.Button(
            self.root,
            text="   x-   ",
            command=lambda: self.translate_polyhedron(-1, 0, 0),
        )
        self.translation_x_minus_button.grid(row=row_count, column=2)

        self.translation_y_plus_button = tk.Button(
            self.root,
            text="   y+   ",
            command=lambda: self.translate_polyhedron(0, 1, 0),
        )
        self.translation_y_plus_button.grid(row=row_count, column=3)

        self.translation_y_minus_button = tk.Button(
            self.root,
            text="   y-   ",
            command=lambda: self.translate_polyhedron(0, -1, 0),
        )
        self.translation_y_minus_button.grid(row=row_count, column=4)

        self.translation_z_plus_button = tk.Button(
            self.root,
            text="   z+   ",
            command=lambda: self.translate_polyhedron(0, 0, 1),
        )
        self.translation_z_plus_button.grid(row=row_count, column=5)

        self.translation_z_minus_button = tk.Button(
            self.root,
            text="   z-   ",
            command=lambda: self.translate_polyhedron(0, 0, -1),
        )
        self.translation_z_minus_button.grid(row=row_count, column=6)

        ### Rotation ###
        row_count += 1

        entry_width = 5

        self.rotation_label = tk.Label(self.root, text="Rotation:")
        self.rotation_label.grid(row=row_count, column=0)

        self.rotation_angle_label = tk.Label(self.root, text="a, (x,y,z):")
        self.rotation_angle_label.grid(row=row_count, column=1)

        self.angle_entry = tk.Entry(self.root, width=entry_width)
        self.angle_entry.grid(row=row_count, column=2)
        self.angle_entry.insert(0, "2")

        self.rotation_x_entry = tk.Entry(self.root, width=entry_width)
        self.rotation_x_entry.grid(row=row_count, column=3)
        self.rotation_x_entry.insert(0, "1")

        self.rotation_y_entry = tk.Entry(self.root, width=entry_width)
        self.rotation_y_entry.grid(row=row_count, column=4)
        self.rotation_y_entry.insert(0, "0")

        self.rotation_z_entry = tk.Entry(self.root, width=entry_width)
        self.rotation_z_entry.grid(row=row_count, column=5)
        self.rotation_z_entry.insert(0, "0")

        self.rotate_button = tk.Button(
            self.root,
            text="rotate",
            command=self.rotate_polyhedron,
        )
        self.rotate_button.grid(row=row_count, column=6)

        ### Rotation around axis through center ###
        row_count += 1

        self.rotation_axis_label = tk.Label(self.root, text="Rotate around axis through center:")
        self.rotation_axis_label.grid(row=row_count, column=0)

        self.rotate_x_axis_button = tk.Button(
            self.root, text="X axis", command=lambda: self.rotate_around_axis("x")
        )
        self.rotate_x_axis_button.grid(row=row_count, column=1)

        self.rotate_y_axis_button = tk.Button(
            self.root, text="Y axis", command=lambda: self.rotate_around_axis("y")
        )
        self.rotate_y_axis_button.grid(row=row_count, column=2)

        self.rotate_z_axis_button = tk.Button(
            self.root, text="Z axis", command=lambda: self.rotate_around_axis("z")
        )
        self.rotate_z_axis_button.grid(row=row_count, column=3)

        self.axis_angle_label = tk.Label(self.root, text="Angle:")
        self.axis_angle_label.grid(row=row_count, column=4)

        self.axis_angle_entry = tk.Entry(self.root, width=entry_width)
        self.axis_angle_entry.grid(row=row_count, column=5)
        self.axis_angle_entry.insert(0, "30")

        ### Scale ###
        row_count += 1

        self.scale_label = tk.Label(self.root, text="Scale:")
        self.scale_label.grid(row=row_count, column=0)

        self.scale_x_plus_button = tk.Button(
            self.root,
            text="   x+   ",
            command=lambda: self.scale_polyhedron(1, 0, 0),
        )
        self.scale_x_plus_button.grid(row=row_count, column=1)

        self.scale_x_minus_button = tk.Button(
            self.root,
            text="   x-   ",
            command=lambda: self.scale_polyhedron(-1, 0, 0),
        )
        self.scale_x_minus_button.grid(row=row_count, column=2)

        self.scale_y_plus_button = tk.Button(
            self.root,
            text="   y+   ",
            command=lambda: self.scale_polyhedron(0, 1, 0),
        )
        self.scale_y_plus_button.grid(row=row_count, column=3)

        self.scale_y_minus_button = tk.Button(
            self.root,
            text="   y-   ",
            command=lambda: self.scale_polyhedron(0, -1, 0),
        )
        self.scale_y_minus_button.grid(row=row_count, column=4)

        self.scale_z_plus_button = tk.Button(
            self.root,
            text="   z+   ",
            command=lambda: self.scale_polyhedron(0, 0, 1),
        )
        self.scale_z_plus_button.grid(row=row_count, column=5)

        self.scale_z_minus_button = tk.Button(
            self.root,
            text="   z-   ",
            command=lambda: self.scale_polyhedron(0, 0, -1),
        )
        self.scale_z_minus_button.grid(row=row_count, column=6)

        ### Reflection ###
        row_count += 1

        self.reflection_label = tk.Label(self.root, text="Reflection:")
        self.reflection_label.grid(row=row_count, column=0, rowspan=2)

        self.reflection_normal_label = tk.Label(self.root, text="Normal:")
        self.reflection_normal_label.grid(row=row_count, column=1)

        self.reflection_normal_x_entry = tk.Entry(self.root, width=entry_width)
        self.reflection_normal_x_entry.grid(row=row_count, column=2)
        self.reflection_normal_x_entry.insert(0, "1")

        self.reflection_normal_y_entry = tk.Entry(self.root, width=entry_width)
        self.reflection_normal_y_entry.grid(row=row_count, column=3)
        self.reflection_normal_y_entry.insert(0, "0")

        self.reflection_normal_z_entry = tk.Entry(self.root, width=entry_width)
        self.reflection_normal_z_entry.grid(row=row_count, column=4)
        self.reflection_normal_z_entry.insert(0, "1")

        self.reflect_button = tk.Button(
            self.root,
            text="Reflect",
            command=self.reflect_polyhedron,
        )
        self.reflect_button.grid(row=row_count, column=5, columnspan=2, rowspan=2)

        row_count += 1

        self.reflection_point_label = tk.Label(self.root, text="Point:")
        self.reflection_point_label.grid(row=row_count, column=1)

        self.reflection_point_x_entry = tk.Entry(self.root, width=entry_width)
        self.reflection_point_x_entry.grid(row=row_count, column=2)
        self.reflection_point_x_entry.insert(0, "1")

        self.reflection_point_y_entry = tk.Entry(self.root, width=entry_width)
        self.reflection_point_y_entry.grid(row=row_count, column=3)
        self.reflection_point_y_entry.insert(0, "0")

        self.reflection_point_z_entry = tk.Entry(self.root, width=entry_width)
        self.reflection_point_z_entry.grid(row=row_count, column=4)
        self.reflection_point_z_entry.insert(0, "0")

        ### Rotation around a Line ###
        row_count += 1

        self.rotation_around_line_label = tk.Label(self.root, text="Around line:")
        self.rotation_around_line_label.grid(row=row_count, column=0, rowspan=2)

        self.rotation_line_point1_label = tk.Label(self.root, text="Point 1:")
        self.rotation_line_point1_label.grid(row=row_count, column=1)

        self.rotation_line_point1_x_entry = tk.Entry(self.root, width=entry_width)
        self.rotation_line_point1_x_entry.grid(row=row_count, column=2)
        self.rotation_line_point1_x_entry.insert(0, "0")

        self.rotation_line_point1_y_entry = tk.Entry(self.root, width=entry_width)
        self.rotation_line_point1_y_entry.grid(row=row_count, column=3)
        self.rotation_line_point1_y_entry.insert(0, "0")

        self.rotation_line_point1_z_entry = tk.Entry(self.root, width=entry_width)
        self.rotation_line_point1_z_entry.grid(row=row_count, column=4)
        self.rotation_line_point1_z_entry.insert(0, "0")

        self.rotation_angle_label = tk.Label(self.root, text="Angle:")
        self.rotation_angle_label.grid(row=row_count, column=5)

        self.rotation_angle_entry = tk.Entry(self.root, width=entry_width)
        self.rotation_angle_entry.grid(row=row_count, column=6)
        self.rotation_angle_entry.insert(0, "30")

        row_count += 1

        self.rotation_line_point2_label = tk.Label(self.root, text="Point 2:")
        self.rotation_line_point2_label.grid(row=row_count, column=1)

        self.rotation_line_point2_x_entry = tk.Entry(self.root, width=entry_width)
        self.rotation_line_point2_x_entry.grid(row=row_count, column=2)
        self.rotation_line_point2_x_entry.insert(0, "1")

        self.rotation_line_point2_y_entry = tk.Entry(self.root, width=entry_width)
        self.rotation_line_point2_y_entry.grid(row=row_count, column=3)
        self.rotation_line_point2_y_entry.insert(0, "0")

        self.rotation_line_point2_z_entry = tk.Entry(self.root, width=entry_width)
        self.rotation_line_point2_z_entry.grid(row=row_count, column=4)
        self.rotation_line_point2_z_entry.insert(0, "0")

        self.rotate_around_line_button = tk.Button(
            self.root,
            text="Rotate",
            command=self.rotate_around_line_polyhedron,
        )
        self.rotate_around_line_button.grid(row=row_count, column=5, columnspan=2)

        ### Change polyhedron and projection ###
        row_count += 1

        self.selected_polyhedron_name = tk.StringVar()
        self.selected_polyhedron_name.set(self.polyhedrons_names[0])

        self.polyhedrons_dropdown = tk.OptionMenu(
            self.root,
            self.selected_polyhedron_name,
            *self.polyhedrons_names,
            command=self.select_polyhedron,
        )
        self.polyhedrons_dropdown.grid(row=row_count, column=1, columnspan=3)

        self.selected_projection = tk.StringVar()
        self.selected_projection.set(self.projection_types[0])

        self.projection_dropdown = tk.OptionMenu(
            self.root,
            self.selected_projection,
            *self.projection_types,
            command=self.select_projection,
        )
        self.projection_dropdown.grid(row=row_count, column=4, columnspan=3)

        # ========== НОВЫЕ ВИДЖЕТЫ ДЛЯ lab7.py ==========
        row_count += 1

        # Загрузка и сохранение OBJ
        tk.Button(self.root, text="Load OBJ File", command=self.load_obj).grid(
            row=row_count, column=0, padx=5, pady=5
        )
        tk.Button(self.root, text="Save OBJ File", command=self.save_obj).grid(
            row=row_count, column=1, padx=5, pady=5
        )

        row_count += 1

        # Поля для фигуры вращения
        tk.Label(self.root, text="Points (x,y,z; x,y,z):").grid(row=row_count, column=0)
        self.points_entry = tk.Entry(self.root, width=30)
        self.points_entry.grid(row=row_count, column=1, columnspan=2)
        self.points_entry.insert(0, "0,0,0; 1,0,0; 1,1,0")

        tk.Label(self.root, text="Axis:").grid(row=row_count, column=3)
        self.axis_var = tk.StringVar(value="z")
        tk.OptionMenu(self.root, self.axis_var, "x", "y", "z").grid(row=row_count, column=4)

        tk.Label(self.root, text="Segments:").grid(row=row_count, column=5)
        self.segments_entry = tk.Entry(self.root, width=10)
        self.segments_entry.grid(row=row_count, column=6)
        self.segments_entry.insert(0, "12")

        row_count += 1

        tk.Button(self.root, text="Generate Revolve", command=self.generate_revolve).grid(
            row=row_count, column=0, columnspan=7, pady=5
        )

        row_count += 1

        # Поля для поверхности
        tk.Label(self.root, text="Surface Function:").grid(row=row_count, column=0)
        self.func_var = tk.StringVar(value="sin(sqrt(x^2+y^2))")
        self.functions = {
            "sin(sqrt(x^2+y^2))": lambda x, y: math.sin(math.sqrt(x**2 + y**2)),
            "x^2 - y^2": lambda x, y: x**2 - y**2,
            "cos(x)*sin(y)": lambda x, y: math.cos(x) * math.sin(y),
        }
        tk.OptionMenu(self.root, self.func_var, *self.functions.keys()).grid(row=row_count, column=1)

        row_count += 1

        tk.Label(self.root, text="X range:").grid(row=row_count, column=0)
        self.x0_entry = tk.Entry(self.root, width=8)
        self.x0_entry.grid(row=row_count, column=1)
        self.x0_entry.insert(0, "-5")
        tk.Label(self.root, text="to").grid(row=row_count, column=2)
        self.x1_entry = tk.Entry(self.root, width=8)
        self.x1_entry.grid(row=row_count, column=3)
        self.x1_entry.insert(0, "5")

        tk.Label(self.root, text="Y range:").grid(row=row_count, column=4)
        self.y0_entry = tk.Entry(self.root, width=8)
        self.y0_entry.grid(row=row_count, column=5)
        self.y0_entry.insert(0, "-5")
        tk.Label(self.root, text="to").grid(row=row_count, column=6)
        self.y1_entry = tk.Entry(self.root, width=8)
        self.y1_entry.grid(row=row_count, column=7)
        self.y1_entry.insert(0, "5")

        row_count += 1

        tk.Label(self.root, text="Segments (n):").grid(row=row_count, column=0)
        self.n_segments_entry = tk.Entry(self.root, width=8)
        self.n_segments_entry.grid(row=row_count, column=1)
        self.n_segments_entry.insert(0, "20")

        tk.Button(self.root, text="Generate Surface", command=self.generate_surface).grid(
            row=row_count, column=2, columnspan=3, pady=5
        )

        row_count += 1

        # Холст
        self.canvas = tk.Canvas(self.root, width=400, height=400, bg="white")
        self.canvas.grid(row=row_count, column=0, columnspan=8, pady=10)

        self.root.bind("<MouseWheel>", self.on_mouse_wheel)

    # ========== Методы для работы с OBJ файлами ==========
    
    def load_obj(self):
        filepath = filedialog.askopenfilename(filetypes=[("OBJ Files", "*.obj")])
        if filepath:
            try:
                self.polyhedron = load_from_obj(filepath)
                self.redraw()
                messagebox.showinfo("Success", "OBJ file loaded successfully!")
            except Exception as e:
                messagebox.showerror("Error", f"Failed to load OBJ file: {str(e)}")

    def save_obj(self):
        if not self.polyhedron:
            messagebox.showerror("Error", "No polyhedron to save!")
            return
        filepath = filedialog.asksaveasfilename(
            defaultextension=".obj", filetypes=[("OBJ Files", "*.obj")]
        )
        if filepath:
            try:
                save_to_obj(self.polyhedron, filepath)
                messagebox.showinfo("Success", "OBJ file saved successfully!")
            except Exception as e:
                messagebox.showerror("Error", f"Failed to save OBJ file: {str(e)}")

    # ========== Метод для создания фигуры вращения ==========
    
    def generate_revolve(self):
        try:
            # Парсим точки
            points_str = self.points_entry.get()
            points = []
            for point_str in points_str.split(';'):
                coords = [float(c.strip()) for c in point_str.split(',')]
                if len(coords) != 3:
                    raise ValueError("Each point must have exactly 3 coordinates (x,y,z)")
                points.append(coords)
            
            # Получаем ось вращения
            axis = self.axis_var.get()
            
            # Получаем количество сегментов
            segments = int(self.segments_entry.get())
            if segments < 3:
                raise ValueError("Number of segments must be at least 3")
            
            # Создаем фигуру вращения
            self.polyhedron = self.create_revolved_shape(points, axis, segments)
            self.redraw()
            messagebox.showinfo("Success", f"Revolved shape created with {len(self.polyhedron.vertices)} vertices!")
            
        except ValueError as e:
            messagebox.showerror("Error", f"Invalid input: {str(e)}")
        except Exception as e:
            messagebox.showerror("Error", f"Failed to generate revolve: {str(e)}")

    def create_revolved_shape(self, points, axis, segments):
        """Создает фигуру вращения из заданных точек вокруг оси"""
        vertices = []
        edges = set()
        faces = []
        
        angle_step = 2 * math.pi / segments
        
        # Создаем вершины
        for i in range(segments):
            angle = i * angle_step
            
            # Матрица вращения в зависимости от оси
            if axis == 'x':
                rot_matrix = np.array([
                    [1, 0, 0],
                    [0, math.cos(angle), -math.sin(angle)],
                    [0, math.sin(angle), math.cos(angle)]
                ])
            elif axis == 'y':
                rot_matrix = np.array([
                    [math.cos(angle), 0, math.sin(angle)],
                    [0, 1, 0],
                    [-math.sin(angle), 0, math.cos(angle)]
                ])
            else:  # 'z'
                rot_matrix = np.array([
                    [math.cos(angle), -math.sin(angle), 0],
                    [math.sin(angle), math.cos(angle), 0],
                    [0, 0, 1]
                ])
            
            # Поворачиваем каждую точку
            for point in points:
                rotated_point = np.dot(rot_matrix, point)
                vertices.append(Point3D(rotated_point[0], rotated_point[1], rotated_point[2]))
        
        # Создаем грани и ребра
        for i in range(segments):
            next_i = (i + 1) % segments
            for j in range(len(points) - 1):
                # Индексы вершин для четырехугольной грани
                v1 = i * len(points) + j
                v2 = i * len(points) + j + 1
                v3 = next_i * len(points) + j + 1
                v4 = next_i * len(points) + j
                
                # Добавляем грань
                faces.append(Face([v1, v2, v3, v4]))
                
                # Добавляем ребра
                edges.add((v1, v2))
                edges.add((v2, v3))
                edges.add((v3, v4))
                edges.add((v4, v1))
        
        return Polyhedron3D(vertices, list(edges), faces)

    # ========== Метод для создания поверхности ==========
    
    def generate_surface(self):
        try:
            # Получаем параметры
            x0 = float(self.x0_entry.get())
            x1 = float(self.x1_entry.get())
            y0 = float(self.y0_entry.get())
            y1 = float(self.y1_entry.get())
            n = int(self.n_segments_entry.get())
            
            if n < 1:
                raise ValueError("Number of segments must be at least 1")
            
            # Получаем функцию
            func_name = self.func_var.get()
            func = self.functions[func_name]
            
            # Создаем поверхность
            self.polyhedron = self.create_surface_mesh(x0, x1, y0, y1, n, func)
            self.redraw()
            messagebox.showinfo("Success", f"Surface created with {len(self.polyhedron.vertices)} vertices!")
            
        except ValueError as e:
            messagebox.showerror("Error", f"Invalid input: {str(e)}")
        except Exception as e:
            messagebox.showerror("Error", f"Failed to generate surface: {str(e)}")

    def create_surface_mesh(self, x0, x1, y0, y1, n, func):
        """Создает сетку поверхности"""
        vertices = []
        edges = set()
        faces = []
        
        # Создаем вершины
        for i in range(n + 1):
            x = x0 + (x1 - x0) * i / n
            for j in range(n + 1):
                y = y0 + (y1 - y0) * j / n
                z = func(x, y)
                vertices.append(Point3D(x, y, z))
        
        # Создаем грани и ребра
        for i in range(n):
            for j in range(n):
                # Индексы вершин для четырехугольной грани
                v1 = i * (n + 1) + j
                v2 = i * (n + 1) + j + 1
                v3 = (i + 1) * (n + 1) + j + 1
                v4 = (i + 1) * (n + 1) + j
                
                # Добавляем грань
                faces.append(Face([v1, v2, v3, v4]))
                
                # Добавляем ребра
                edges.add((v1, v2))
                edges.add((v2, v3))
                edges.add((v3, v4))
                edges.add((v4, v1))
        
        return Polyhedron3D(vertices, list(edges), faces)

    # ========== Методы из lab6.py ==========

    def select_polyhedron(self, selected_value):
        print(f"Selected polyhedron: {selected_value}")
        self.polyhedron_name = selected_value
        self.polyhedron = get_polyhedron(self.polyhedron_name)
        self.redraw()

    def select_projection(self, selected_value):
        print(f"Selected projection: {selected_value}")
        self.projection_type = selected_value
        self.redraw()

    def on_mouse_wheel(self, event):
        if event.delta > 0:
            print("Scroll up")
            self.camera_position[0] += 1
            self.camera_position[1] += 1
            self.camera_position[2] += 1
            self.redraw()
        else:
            print("Scroll down")
            self.camera_position[0] -= 1
            self.camera_position[1] -= 1
            self.camera_position[2] -= 1
            self.redraw()

    def change_camera_pos(self, com):
        if com == "x+":
            self.camera_position[0] += 1
        elif com == "x-":
            self.camera_position[0] -= 1
        elif com == "y+":
            self.camera_position[1] += 1
        elif com == "y-":
            self.camera_position[1] -= 1
        elif com == "z+":
            self.camera_position[2] += 1
        elif com == "z-":
            self.camera_position[2] -= 1
        self.redraw()

    def change_look_at(self, com):
        if com == "x+":
            self.camera_look_at[0] += 1
        elif com == "x-":
            self.camera_look_at[0] -= 1
        elif com == "y+":
            self.camera_look_at[1] += 1
        elif com == "y-":
            self.camera_look_at[1] -= 1
        elif com == "z+":
            self.camera_look_at[2] += 1
        elif com == "z-":
            self.camera_look_at[2] -= 1
        self.redraw()

    def translate_polyhedron(self, x, y, z):
        self.polyhedron.translate(x, y, z)
        self.redraw()

    def rotate_polyhedron(self):
        try:
            angle = float(self.angle_entry.get())
            axis_x = float(self.rotation_x_entry.get())
            axis_y = float(self.rotation_y_entry.get())
            axis_z = float(self.rotation_z_entry.get())
            self.polyhedron.rotate(angle, np.array([axis_x, axis_y, axis_z]))
            self.redraw()
        except ValueError:
            messagebox.showerror("Error", "Invalid rotation parameters")

    def rotate_around_axis(self, axis):
        try:
            angle_deg = float(self.axis_angle_entry.get())
            angle_rad = np.radians(angle_deg)
            
            if axis == "x":
                axis_direction = [1, 0, 0]
            elif axis == "y":
                axis_direction = [0, 1, 0]
            elif axis == "z":
                axis_direction = [0, 0, 1]
                
            self.polyhedron.rotate_around_axis_through_center(angle_rad, axis_direction)
            self.redraw()
        except ValueError:
            messagebox.showerror("Error", "Invalid angle")

    def scale_polyhedron(self, x, y, z):
        try:
            # Используем множитель 0.1 для более плавного масштабирования
            scale_factor = 0.1
            self.polyhedron.scale(1 + x * scale_factor, 1 + y * scale_factor, 1 + z * scale_factor)
            self.redraw()
        except Exception as e:
            messagebox.showerror("Error", f"Scale error: {str(e)}")

    def reflect_polyhedron(self):
        try:
            normal_x = float(self.reflection_normal_x_entry.get())
            normal_y = float(self.reflection_normal_y_entry.get())
            normal_z = float(self.reflection_normal_z_entry.get())

            point_x = float(self.reflection_point_x_entry.get())
            point_y = float(self.reflection_point_y_entry.get())
            point_z = float(self.reflection_point_z_entry.get())

            normal = np.array([normal_x, normal_y, normal_z])
            point_on_plane = np.array([point_x, point_y, point_z])

            self.polyhedron.reflect(normal, point_on_plane)
            self.redraw()
        except ValueError:
            messagebox.showerror("Error", "Invalid reflection parameters")

    def rotate_around_line_polyhedron(self):
        try:
            point1_x = float(self.rotation_line_point1_x_entry.get())
            point1_y = float(self.rotation_line_point1_y_entry.get())
            point1_z = float(self.rotation_line_point1_z_entry.get())

            point2_x = float(self.rotation_line_point2_x_entry.get())
            point2_y = float(self.rotation_line_point2_y_entry.get())
            point2_z = float(self.rotation_line_point2_z_entry.get())

            angle_deg = float(self.rotation_angle_entry.get())
            angle_rad = np.radians(angle_deg)

            point1 = np.array([point1_x, point1_y, point1_z])
            point2 = np.array([point2_x, point2_y, point2_z])

            self.polyhedron.rotate_around_line(point1, point2, angle_rad)
            self.redraw()
        except ValueError:
            messagebox.showerror("Error", "Invalid rotation line parameters")

    def start(self):
        self.polyhedron = get_polyhedron(self.polyhedron_name)
        self.redraw()
        self.root.mainloop()

    def redraw(self):
        if not self.polyhedron:
            return

        print(f"Camera position: {self.camera_position}, look_at: {self.camera_look_at}")
        self.canvas.delete("all")

        self.camera = Camera(
            position=self.camera_position,
            look_at=self.camera_look_at,
            up_vector=self.camera_up_vector,
        )
        self.view_matrix = self.camera.get_view_matrix()
        self.projection_matrix = get_projection_matrix(self.projection_type)
        self.drawer = PolyhedronDrawer(
            self.canvas, self.polyhedron, self.projection_matrix, 
            self.view_matrix, self.projection_type
        )
        self.drawer.draw()


if __name__ == "__main__":
    root = tk.Tk()
    main_window = MainWindow(root=root)
    main_window.start()