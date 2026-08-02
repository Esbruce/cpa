# The below import are all that should be used in this assignment. Additional libraries are not allowed.
# python3 path_planning.py -file map2.csv --occupancy
# python3 path_planning.py -file map2.csv --rrt

import numpy as np 
import math 
import scipy.sparse.csgraph 
import matplotlib.pyplot as plt 
import random 
import argparse
import collections
import sys
import csv

'''
==============================
The code below here is for your occupancy grid solution
==============================
'''

def read_map_from_file(filename):
    '''
    This functions reads a csv file describing a map and returns the map data
    Inputs:
        - filename (string): name of the file to read
    Outputs:
        - map (tuple): A map is a tuple of the form (grid_size, start_pos, goal_pos, [obstacles])
            grid_size is an tuple (length, height) representing the size of the map
            start_pos is a tuple (x, y) representing the x,y coordinates of the start position
            goal_pos is a tuple (x, y) representing the x,y coordinate of the goal position
            obstacles is a list of tuples. Each tuple represents a single  circular obstacle and is of the form (x, y, radius).
                x is an integer representing the x coordinate of the obstacle
                y is an integer representing the y coordinate of the obstacle
                radius is an integer representing the radius of the obstacle
    '''
    # Add code to ensure that the directory is correct for the open file function

    filename = "maps\\" + filename 

    with open(filename, 'r',) as map:

        # Extract each line of the map file into a list
        
        lines = map.readlines()

        # Create a list that can be appended with obstacles
        
        obstacles = []

        # Make a list that can be appened with the map dimensions and data

        map = []

        # Iterate through each item in the lines list (through each line)

        for i ,  line in enumerate(lines):

            # Remove the spaces and commas

            row = line.strip().split(',')

            # Make a list that can be appended with float values that are just object type updates of the original line data

            float_row = []

            # Iterate through each item in each line and append the float_row list

            for element in row:
               
               element = float(element)

               float_row.append(element)
            
            # Recognise the format of the map file and appened the map list with the lines of the file that containt the map data


            if i < 3:

                # These lines contain the dimensions, start point and goal point of the map

                map.append(tuple(float_row))

            else:

                # These lines contain the obstacles 

                obstacles.append(tuple(float_row))
        
        # Add the tuple containing each of the obstacles to the map list

        map.append(obstacles)

        # Convert the map list into a tuple

        map = tuple(map) 

        print(f'map = {map}')

    return map
    pass

def make_occupancy_grid_from_map(map_data, cell_size=5):
    '''
    This function takes a map and a cell size (the physical size of one "cell" in the grid) and returns a 2D numpy array, 
    with each cell containing a '1' if it is occupied and '0' if it is empty
    Inputs: map (tuple) - see read_map_from_file for description.
    Outputs: occupancy_grid - 2D numpy array
    '''

    # Gain the dimensions of the map 

    occ_grid_size_x = map_data[0][0]
    occ_grid_size_y = map_data[0][1]  

    occ_num_cells_x = int(occ_grid_size_x / cell_size)
    print(f'num_cells_x = {occ_num_cells_x}')

    occ_num_cells_y = int(occ_grid_size_y / cell_size)
    print(f'num_cells_y = {occ_num_cells_y}')

    # Extract a tuples representing the circles in each map

    circles = map_data[3]
    print(circles)

    # Create a empty occupancy grid that can later be appended
    
    occupancy_grid = np.zeros((occ_num_cells_x , occ_num_cells_y), dtype= int)


   # Iterate through each cell in the occupancy grid

    for x_cell_index in range(occ_num_cells_x):
        for y_cell_index in range(occ_num_cells_y):

            # Calculate the boundary coordinates of each cell 

            x_min = x_cell_index * cell_size 
            x_max = (x_cell_index + 1) * cell_size
            y_min = y_cell_index * cell_size
            y_max = (y_cell_index + 1) * cell_size 

            # Iterate through the circles

            for cx , cy , r  in circles:

                # Find the point in each cell that is closest to the centre of the circle
                
                ''' 
                This is done by determing which of three cases apply. 
                1) The centre of the circle is the left of the cells left boundary (returns coordinate of the left x boundary of the cell). 
                2) The centre of the circle is the right of the cells right boundary (returns coordinate of the right x boundary of the cell).
                3) The centre of the circle is inbetween the left and right boundaries of the cell (returns x coordinate of the centre of the circle). 
                The same logic applies for the y direction 
                '''
                
                closest_x = max(x_min, min(cx, x_max)) 
                closest_y = max(y_min, min(cy, y_max))

                # Calculating the distance of the centre of the circle to the point in the cell that is closest to the centre of the circle

                dist_sq = (cx - closest_x)**2 + (cy - closest_y)**2 

                # Check that the circle encompasses the point in the cell that is closest to it's centre to check occupancy and append the occupancy grid accordingly

                if dist_sq <= r**2:
                    occupancy_grid[x_cell_index, y_cell_index] = 1
                    break
    
    print(f'occupancy_grid: {occupancy_grid}')
    return occupancy_grid

    pass

def make_adjacency_matrix_from_occupancy_grid(occupancy_grid):
    """
    Converts an occupancy grid (2D numpy array) into an adjacency matrix.
    Cells are considered connected (with a cost of 1) if they are horizontally or vertically adjacent,
    provided both the current cell and the neighbor are free (0). Occupied cells (1) are not traversable.
    
    Inputs:
        occupancy_grid - 2D numpy array where 1 represents an occupied cell and 0 represents a free cell.
    Outputs:
        A 2D numpy array of shape (M, M) where M = N_cells_x * N_cells_y.
        Element (i,j) is 1 if node i is connected to node j (and cost is 1), and 0 otherwise.
    """
    import numpy as np  # Ensure numpy is imported

    num_cells_x, num_cells_y = occupancy_grid.shape
    total_cells = occupancy_grid.size

    # Initialize the adjacency matrix with zeros (no connections by default)
    adjacency_matrix = np.zeros((total_cells, total_cells), dtype=int)

    for occ_cell_x in range(num_cells_x):
        for occ_cell_y in range(num_cells_y):

            current_index = occ_cell_x * num_cells_y + occ_cell_y 

            # Only add edges if the current cell is free
            if occupancy_grid[occ_cell_x, occ_cell_y] == 0:
                # Check left neighbor
                if occ_cell_y > 0 and occupancy_grid[occ_cell_x, occ_cell_y - 1] == 0:
                    left_index = occ_cell_x * num_cells_y + (occ_cell_y - 1)
                    adjacency_matrix[current_index, left_index] = 1

                # Check right neighbor
                if occ_cell_y < num_cells_y - 1 and occupancy_grid[occ_cell_x, occ_cell_y + 1] == 0:
                    right_index = occ_cell_x * num_cells_y + (occ_cell_y + 1)
                    adjacency_matrix[current_index, right_index] = 1

                # Check above neighbor
                if occ_cell_x > 0 and occupancy_grid[occ_cell_x - 1, occ_cell_y] == 0:
                    above_index = (occ_cell_x - 1) * num_cells_y + occ_cell_y
                    adjacency_matrix[current_index, above_index] = 1

                # Check below neighbor
                if occ_cell_x < num_cells_x - 1 and occupancy_grid[occ_cell_x + 1, occ_cell_y] == 0:
                    below_index = (occ_cell_x + 1) * num_cells_y + occ_cell_y
                    adjacency_matrix[current_index, below_index] = 1

    print(f'adjacency_matrix:\n{adjacency_matrix}')
    return adjacency_matrix
    pass

def get_path_from_predecessors(predecessors, map_data, cell_size=5):
    '''
    This function takes a predecessors matrix, map_data and cell_size as input and returns the path from start to goal position. 
    We take the mid-point of each cell as the (x, y) coordinate for the path.
    Inputs: predecessors - a 2D numpy array (size = M = NxN, where N is the length of an occupancy grid) produced by scipy's implementation of Dijkstra's algorithm.
            Each element i tells us the index of the node we should travel to if we are in node j. 
            map_data -  (tuple) see read_map_from_file for description.
            cell_size - (integer) the physical size corresponding to a single cell in the grid.
    Outputs: path - A list of tuples (x, y), where (x, y) are the coordinates of a position we can travel to in the map. 
    '''

    # Extract dimensions of predecessor matrix for later use

    maximum_nodes_index = np.shape(predecessors)[0]                                                                                         
   

    # Find occupancy grid data required

    occ_grid_size_y = map_data[0][1]  
    occ_grid_size_x = map_data[0][0]
    

    occ_num_cols = int(occ_grid_size_y / cell_size)
    print(f'num_cells_y = {occ_num_cols}')
    

    # Extract start and goal positions from map_data

    occ_start_i , occ_start_j = map_data[1] 
    occ_start_i = int((occ_start_i - 1)/ cell_size)
    occ_start_j = int((occ_start_j - 1) / cell_size)
    print(f'Occ Grid Start occ_cell_x_index , occ_cell_y_index = {occ_start_i, occ_start_j}')

    occ_end_i , occ_end_j = map_data[2]
    occ_end_i = int((occ_end_i ) / cell_size)
    occ_end_j = int((occ_end_j ) / cell_size)
    print(f'Occ Grid End occ_cell_x_index , occ_cell_y_index = {occ_end_i, occ_end_j}')

    # Convert these positions into indices into the occ_cell_x_index and occ_cell_y_index of the predecessor grid. (Where occ_cell_x_index =occ_cell_y_index)

    start_node_index = occ_start_i * occ_num_cols + occ_start_j
    print(f'Start node index for predecessor grid: {start_node_index}')

    end_node_index = occ_end_i * occ_num_cols + occ_end_j
    print(f'End node index for predecessor grid: {end_node_index}')

    # Create a list that node indexes on the route can be written to. We have initialised it with the goal node.

    path_nodes = [end_node_index]

    # Initialise the current node index as the end index as we will create are path_nodes in reverse due to the nature of predecessor matrix

    pred_i_index = start_node_index
    current_pred_j_index = end_node_index
    

    # Create loop where we iterate though the nodes until until the curent and start nodes are equal occ_cell_x_index.e the path_nodes is complete

    while current_pred_j_index != pred_i_index:

        if (0 <= pred_i_index <= maximum_nodes_index) and (0 <= current_pred_j_index <= maximum_nodes_index):
            predecessor = predecessors[pred_i_index][current_pred_j_index]
            current_pred_j_index = predecessor
            path_nodes.append(current_pred_j_index)
        elif not (0 <= pred_i_index <= maximum_nodes_index) or not (0 <= current_pred_j_index <= maximum_nodes_index):
            path_nodes = []
            print('This path is not possible')
            break
    
    
    path_nodes = path_nodes[::-1] 
    
    # Convert the list of path_nodes cell index's into a list of tuples that contain the coordinates of each cell centre. First I convert back to the node index's of the occupancy grid.

    path_coordinates = []
    

    for node in path_nodes:
        j_index = node // occ_num_cols
        i_index = node % occ_num_cols
        y_coordinate = float((i_index * cell_size) + (cell_size/2))
        x_coordinate = float((j_index * cell_size) + (cell_size/2))
        tuple = (x_coordinate, y_coordinate)
        path_coordinates.append(tuple)

    if len(path_coordinates) > 0:
        print(f'Path coordinates from start to goal: {path_coordinates}')
        path_coordinates.append(map_data[2])
        path_coordinates.insert(0, map_data[1])
    
    
    return path_coordinates

    pass

def plot_map(ax, map_data):
    '''
    This function plots a map given a description of the map
    Inputs:
    ax (matplotlib axis) - the axis the map should be drawn on
    map_data - a tuple describing the map. See definition in read_map_from_file function for details.
    '''
    if map_data:
        start_pos = map_data[1]
        goal_pos = map_data[2]
        obstacles = map_data[3]

        # Plot goal and start positions
        ax.plot(goal_pos[0], goal_pos[1], 'r*', markersize= 5, label="Goal")   # Red star for goal
        ax.plot(start_pos[0], start_pos[1], 'b*', markersize= 5, label="Start")  # Blue star for start

        ax.set_xlabel("X Coordinate")
        ax.set_ylabel("Y Coordinate")
        ax.set_title("Occupancy path planning visualiser")

        ax.legend()
        

        for obstacle in obstacles:
            #Obstacle[0] is x position, [1] is y position and [2] is radius
            c_patch = plt.Circle((obstacle[0], obstacle[1]), obstacle[2], color='red', label = 'Obstacle')
            ax.add_patch(c_patch)
            ax.legend()
    else:
        print("No map data provided- have you implemented read_map_from_file?")
    
def plot_path(ax, path):
    '''
    This function plots the path found by your occupancy grid solution.
    Inputs: ax (matplotlib axis) - the axis object where the path will be drawn
            path (list of tuples) - a list of points (x, y) representing the spatial co-ordinates of a path.
    '''

    if not path:  # Check if path is empty or None
        return 
    
    # Extract x and y coordinates from the list of tuples

    x_coords = [point[0] for point in path]
    print(x_coords)

    y_coords = [point[1] for point in path]
    
    # Plotting  the path as a line connecting all points

    plt.plot(x_coords, y_coords, 'g', linewidth=1, label= 'Path')  # Green line
    ax.legend()
    pass

def test_make_occupancy_grid():
    
    map0 = ((10, 10), (1, 1), (9, 9), [])
    assert np.array_equal(make_occupancy_grid_from_map(map0, cell_size=1), np.zeros((10, 10))), "Test 1 - checking map 0 with cell size 10"
    
    map1 = ((10, 10), (1, 1), (9, 9), [(5, 5, 2)])
    assert np.array_equal(make_occupancy_grid_from_map(map1, cell_size=10), np.array([[1]])), "Test 1 - checking map 1 with cell size 10"
    assert np.array_equal(make_occupancy_grid_from_map(map1, cell_size=5), np.array([[1, 1], [1, 1]])), "Test 2 - checking map 1 with cell size 5"

    map1_cell_size_2_answer = np.array([[0, 0, 0, 0, 0],
        [0, 1, 1, 1, 0],
        [0, 1, 1, 1, 0],
        [0, 1, 1, 1, 0],
        [0, 0, 0, 0, 0]])
    assert np.array_equal(make_occupancy_grid_from_map(map1, cell_size=2), map1_cell_size_2_answer), "Test 3 - checking map 1 with cell size 2"

    map2 = ((100, 100), (1, 1), (9, 9), [(10, 10, 5), (90, 90, 5)])
    map2_answer = np.array([[1, 0, 0, 0, 0], 
        [0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0],
        [0, 0, 0, 0, 1]])

    occupancy_grid1 = np.array([[0, 0, 0],
        [0, 0, 0],
        [0, 0, 0]])

    adjacency_matrix1 = np.array([[0., 1., 0., 1., 0., 0., 0., 0., 0.],
        [1., 0., 1., 0., 1., 0., 0., 0., 0.],
        [0., 1., 0., 0., 0., 1., 0., 0., 0.],
        [1., 0., 0., 0., 1., 0., 1., 0., 0.],
        [0., 1., 0., 1., 0., 1., 0., 1., 0.],
        [0., 0., 1., 0., 1., 0., 0., 0., 1.],
        [0., 0., 0., 1., 0., 0., 0., 1., 0.],
        [0., 0., 0., 0., 1., 0., 1., 0., 1.],
        [0., 0., 0., 0., 0., 1., 0., 1., 0.]])

    assert np.array_equal(make_adjacency_matrix_from_occupancy_grid(occupancy_grid1), adjacency_matrix1)

    occupancy_grid2 = np.array([[1, 1, 1],
        [1, 1, 1],
        [1, 1, 1]])

    adjacency_matrix2 = np.zeros((occupancy_grid2.size, occupancy_grid2.size))

    assert np.array_equal(make_adjacency_matrix_from_occupancy_grid(occupancy_grid2), adjacency_matrix2)

    occupancy_grid3 = np.array([[0, 1, 0],
        [0, 1, 0],
        [0, 1, 0]])

    adjacency_matrix3 = np.array([[0., 0., 0., 1., 0., 0., 0., 0., 0.],
        [0., 0., 0., 0., 0., 0., 0., 0., 0.],
        [0., 0., 0., 0., 0., 1., 0., 0., 0.],
        [1., 0., 0., 0., 0., 0., 1., 0., 0.],
        [0., 0., 0., 0., 0., 0., 0., 0., 0.],
        [0., 0., 1., 0., 0., 0., 0., 0., 1.],
        [0., 0., 0., 1., 0., 0., 0., 0., 0.],
        [0., 0., 0., 0., 0., 0., 0., 0., 0.],
        [0., 0., 0., 0., 0., 1., 0., 0., 0.]])

    assert np.array_equal(make_adjacency_matrix_from_occupancy_grid(occupancy_grid3), adjacency_matrix3)

def test_get_path():
    pass 

def test_occupancy_grid():
    test_make_occupancy_grid()
    pass

def occupancy_grid(file, cell_size=5):

    fig = plt.figure()
    ax = fig.add_subplot(111)
    ax.set_axis_off()

    map_data = read_map_from_file(file)
    plot_map(ax, map_data)
    grid = make_occupancy_grid_from_map(map_data, cell_size)
    adjacency_matrix = make_adjacency_matrix_from_occupancy_grid(grid)
    #You'll need to edit the line below to use Scipy's shortest graph function to find the path for us

    distances, predecessors = scipy.sparse.csgraph.shortest_path(
        csgraph= adjacency_matrix,
        method='D',  # Use Dijkstra's algorithm method to find shortest paths
        directed=False,     
        return_predecessors=True
        )


    path = get_path_from_predecessors(predecessors, map_data, cell_size)


    plot_path(ax, path)

    plt.show()

'''
==============================
The code below here is for your RRT solution
==============================
'''

class Graph: 
    def __init__(self, start, goal):
        self.goal = goal
        self.nodes = [start]

class Node:

    def __init__(self, coordinates):
        self.coordinates = coordinates
        self.x = coordinates[0]
        self.y = coordinates[1]
        self.parent = None
        self.children = []
 
    def __getitem__ (self, index):
        return self.coordinates[index]

    def __str__(self): # How node object will be printed
        return str(self.coordinates)
    
    def __repr__(self): # How node object will be printed
        return str(self.coordinates) 
    
    def distance_squared_to_goal(self, other_node):

        distance_squared = (other_node.x - self.x)**2 + (other_node.y - self.y)**2

        # print(f'(distance_squared) Distance Squared: {distance_squared}')

        return distance_squared
        
    def find_path(self, random_point):

        # Find distances in x and y direction in order to find the vector

        diff_x = random_point.x - self.x 

        diff_y = random_point.y - self.y

        dist = math.sqrt(diff_x**2 + diff_y**2)



        # Check if random point is the minimum point

        if self.x == random_point[0] and self.y == random_point[1]:
            
            unit_vector = (0,0)
        
        # Check if line is vertical to avoid division errors of dividing by zero

        if self.x == random_point[0]:

            gradient = 1

            y_intercept = 0

            unit_vector = (0, diff_y)
        
        # Calculate gradient, y intercept and unit vector

        elif self.x != random_point[0]:

            gradient = ((self.y - random_point[1]) / (self.x - random_point[0])) 

            y_intercept = random_point[1] - (gradient * random_point[0])

            unit_vector = ((diff_x/dist) , (diff_y/dist))

        print(f'(find_path) Gradient: {gradient} , Y intercept: {y_intercept}')

        return gradient, y_intercept, unit_vector
    
    def find_new_node_coordinates(self, gradient, y_intercept, step_size, random_point, unit_vector):

        # Use unit vector in direction of the random point and stepsize to work out the new coordinates
        
        new_x = (self.x + unit_vector[0] * step_size)

        new_y = (self.y + unit_vector[1] * step_size)

        new_coordinates = (new_x, new_y)

        print(f'(find_new_node_coordinates) New Coordinates: {new_coordinates}')

        return new_coordinates
    
class Obstacle:

    def __init__(self, obstacle_data):
        self.cx = obstacle_data[0]
        self.cy = obstacle_data[1]
        self.radius = obstacle_data[2]

    def __repr__(self): # For when object is printed or represented
        return str((self.cx, self.cy, self.radius)) 
    
    def check_start_node_not_inside(self, node):
        return ((self.cx - node.x) ** 2) + ((self.cy - node.y) ** 2) > self.radius ** 2

    def path_and_node_not_within_obstacle(self, gradient, y_intercept, minimum_node, new_node, i, map_data):

        # Exract circle data

        r = self.radius
        x_c = self.cx
        y_c = self.cy

        # Extract the map dimensions

        min_map_x = 0
        min_map_y = 0
        max_map_x = map_data[0][0]
        max_map_y = map_data[0][1]


        # Finding constants of quadratic equation once the equation of the line and the circle are combined

        a = 1 + gradient**2
        b = 2 * (gradient * (y_intercept - y_c) - x_c)   # Fixed the sign and correct formula
        c = x_c**2 + (y_intercept - y_c)**2 - r**2

        has_roots, roots_1, roots_2 = quadratic_root_finder(a, b, c, gradient, y_intercept)

        # Check new node is within map

        if new_node.x < min_map_x or new_node.x > max_map_x or new_node.y < min_map_y or new_node.y > max_map_y:
            return False 
        else:
        
            if has_roots == False:
                print('(path_and_node_not_within_obstacle) New node and path is not within obstacle (has no roots)')
                return True 
            
            elif has_roots == True:


                x_1 = roots_1[0]
                y_1 = roots_1[1]

                x_2 = roots_2[0]
                y_2 = roots_2[1]

                # Find the range of the x and y values for the path line segment whilst considering the map space

                x_max = min(max(minimum_node.x, new_node.x), max_map_x)
                y_max = min(max(minimum_node.y, new_node.y), max_map_y)
                x_min = max(min(minimum_node.x, new_node.x), min_map_x)
                y_min = max(min(minimum_node.y, new_node.y), min_map_y)


                # Check the validity of each interesection point

                # flag being False means path goes through obstacle

                flag_1 = True 
                flag_2 = True


                if (x_min <= x_1 <= x_max) and (y_min <= y_1 <= y_max):
                    flag_1 = False
                if (x_min <= x_2 <= x_max) and (y_min <= y_2 <= y_max):
                    flag_2 = False
                if flag_1 == False or flag_2 == False:
                    print('(path_and_node_not_within_obstacle) Suggested path goes through at least one obstacle (intersection is within range of line segment)')
                    return False
                elif flag_1 == True and flag_2 == True:
                    print('(path_and_node_not_within_obstacle) Suggested path free of obstacles')
                    return True 

def create_single_obstacle(obstacle_data):
    return Obstacle(obstacle_data)

def create_all_obstacles(map_data):
    obstacles_data = map_data[3]

    obstacles = [create_single_obstacle(obstacle) for obstacle in obstacles_data]
    print(f'All Obastacles {obstacles}')
    return obstacles
        
def generate_random_coordinate(map_data):
    
    map_dimensions = map_data[0]
    
    x_max = map_dimensions[0]
    
    y_max = map_dimensions[1]

    ndp = 1
    
    # generate random coordinates within the bounds of the map

    x = round(random.uniform(0, x_max), ndp)
    y = round(random.uniform(0, y_max), ndp)

    print(f'(generate_random_coordinate) Random coordinate: {(x,y)}')

    return (x,y)

def get_minimum_node(nodes, random_coordinate):
        
    # create a new list to be appended with the distances from coordinate to each node

    distances = []

    # iterate through each node and find the distance to the random coordinate.
         
    for node in nodes:

            distance = node.distance_squared_to_goal(random_coordinate) 

            distances.append(distance)
    
    index_of_min = distances.index(min(distances))

    # Find the node associated with the smallest distance

    minimum_node = nodes[index_of_min]

    print(f'(get_minimum_node) Minimum Node: {minimum_node}')

    return minimum_node
    
def quadratic_root_finder(a, b, c, gradient, y_intercept):

    # Find the discriminant of the quadratic equation

    discriminant = b**2 - 4*a*c
        
    # Check the disriminant to find out if the line interesects the circle


    if discriminant < 0:
            return False , None, None
        
    elif discriminant >= 0: 

        ''' Check the coordinates of the points of intersection '''

        # Find the coordinate values

        x_1 = (-b + math.sqrt(discriminant)) / (2*a)
        y_1 = gradient * x_1 + y_intercept

        x_2 = (-b - math.sqrt(discriminant)) / (2*a)
        y_2 = gradient * x_2 + y_intercept

    return True, (x_1, y_1), (x_2, y_2)

def plot_map_rrt(ax, map_data, start_pos, goal_pos, obstacles):
    
    if not map_data:
        print("No map data provided - have you implemented read_map_from_file?")
        return
    
    # Plot goal and start positions
    ax.plot(goal_pos[0], goal_pos[1], 'r*', markersize= 5, label="Goal")   # Red star for goal
    ax.plot(start_pos[0], start_pos[1], 'b*', markersize= 5, label="Start")  # Blue star for start

    # Plot obstacles as circles

    for obstacle in obstacles:
        c_patch = plt.Circle((obstacle.cx, obstacle.cy), obstacle.radius, color='red', alpha=1, label="Obstacle")
        ax.add_patch(c_patch)

    # Labels 

    ax.set_xlabel("X Coordinate")
    ax.set_ylabel("Y Coordinate")
    ax.set_title("RRT Map Visualization")

    
    ax.set_xlim(0 , map_data[0][0])
    ax.set_ylim(0, map_data[0][1])

    ax.legend()

def plot_rrt(ax, path):

    '''
    This function plots the RRT path on a given axis.
    
    Inputs:
    ax (matplotlib axis) - The axis to plot the path on.
    path - A list of (x, y) tuples representing the path.
    '''

    if not path:
        print("No path provided to plot.")
        return

    # Extract x and y coordinates
    x_coords = [point[0] for point in path]
    y_coords = [point[1] for point in path]

    # Plot the path
    ax.plot(x_coords, y_coords, 'g', linewidth= 1, label='Path')  # Green line for path
    ax.scatter(x_coords, y_coords, s = 10, c='red', marker='o', label='Nodes')  # Mark nodes


    ax.legend()

def plot_unused_tree(ax, graph, final_route_nodes):
    """
    Plots the unused tree branches (i.e. edges not part of the final solution)
    on the given matplotlib axis.

    Parameters:
    ax (matplotlib axis): The axis to plot on.
    graph (Graph): The graph containing all tree nodes.
    final_route_nodes (list of Node): The final route from start to goal.
    """

    # Create a set of edges that are part of the final route.
    # Each edge is represented as a tuple: (parent_node, child_node)

    used_edges = set()

    for node in final_route_nodes:

        if node.parent is not None:

            used_edges.add((node.parent, node))
    
    # Loop through all nodes in the graph and plot any edge that is not in used_edges

    for node in graph.nodes:

        if node.parent is not None and ((node.parent, node) not in used_edges):

            ax.plot([node.parent.x, node.x], [node.parent.y, node.y],
                    color='green', linestyle='--', linewidth=0.5)

def test_rrt():
    
    ''' 
    A test that take makes a minimum node that is garunteed to be outside a obstacle and a new_node that is the centre of a obstacle.
    It then checks that the function(path_and_node_is_not_within_obstacle)
    '''
    map_data = read_map_from_file('map2.csv')

    obstacles = create_all_obstacles(map_data)

    test_obstacle = obstacles[1]


    # Find coordinates that are outside of the test obstacle (5 is a buffer)

    min_coords = ((test_obstacle.cx + test_obstacle.radius + 5), (test_obstacle.cy + test_obstacle.radius + 5))

    minimum_node = Node(min_coords)

    new_node = Node((test_obstacle.cx, test_obstacle.cy))

    # Compute the line properties from minimum_node to new_node

    gradient, y_intercept, _ = minimum_node.find_path(new_node)

    # Find the result of the path and node checking function

    result = test_obstacle.path_and_node_not_within_obstacle(gradient, y_intercept, minimum_node, new_node, 0, map_data)
    
    # Assert that the result is False because new_node is inside the obstacle.

    assert result == False, (
        f"Expected path_and_node_not_within_obstacle to return False when new_node is inside the obstacle, "
        f"but got {result}."
    )
    
    print("Test passed: path_and_node_not_within_obstacle correctly returns False for a point inside an obstacle.")

    
    #Your test functions / statements go here.

    pass 

def rrt(map_file, step_size=10, num_points=100):

    # Extract map data from csv file

    map_data = read_map_from_file(map_file)

    # Extract start and goal coordinates and create a node objects

    goal = Node(map_data[2])

    start = Node(map_data[1]) 

    # Create a graph instance although this was actually unnessesary

    graph = Graph(start, goal)

    # Create obstacle of object for each obstacle in map data

    obstacles = create_all_obstacles(map_data)

    # Check intial node is not in a obstacle. (This allows the only the path to be checked for obstacles in the future)

    if any(not obstacle.check_start_node_not_inside(start) for obstacle in obstacles):
        print('Route is not possible')
        return None

    print('Start loop')

    # Do number of iterations set of expanding the tree

    for i in range(num_points):

        # Create a random point

        random_coordinate = Node(generate_random_coordinate(map_data))

        # Find which node in the existing tree is closest to the random poin that has just been generated.

        minimum_node = get_minimum_node(graph.nodes, random_coordinate)

        # Find the information of the path line from the nearest/minimum node to the randomly generated point

        gradient, y_intercept, unit_vector = minimum_node.find_path(random_coordinate) 

        # Using the equation of the paht line and the stepsize find the coordinates of the new node

        new_node = Node(minimum_node.find_new_node_coordinates(gradient, y_intercept, step_size, random_coordinate, unit_vector ))

        # iterate through the obstacles checking that the neither the node or path are in a obstacle

        print(f'iterate through obstacles start')

        # Set a flag
        
        valid_node_and_path = True

        for i, obstacle in enumerate(obstacles):

            print(f'obstacle index: {i}')

            valid_node_and_path = obstacle.path_and_node_not_within_obstacle(gradient, y_intercept, minimum_node, new_node, i, map_data)
            
            if valid_node_and_path == False:
                break 
        
        if valid_node_and_path == False:
            continue
        elif valid_node_and_path == True:
            new_node.parent = minimum_node
            graph.nodes.append(new_node) 
        
        print(f'Nodes = {graph.nodes}')

    # Calculate which node is nearest to the goal 

    nearest_node = get_minimum_node(graph.nodes, goal)

    print(f'Nearest node to goal = {nearest_node}')

    # Backtrack up the tree to the start node to find the path

    current_node = get_minimum_node(graph.nodes, goal)

    nodes_in_path = []

    while current_node is not None and current_node != start:

        nodes_in_path.append(current_node)

        current_node = current_node.parent 

    nodes_in_path.append(start)
        
    route = [(node.x, node.y) for node in reversed(nodes_in_path)]

    # Add the goal as a final node but first check for obstacles

    second_last = nodes_in_path[0]

    gradient, y_intercept, unit_vector = goal.find_path(goal)

    if all(obstacle.path_and_node_not_within_obstacle(gradient, y_intercept, second_last, goal, i, map_data) for i, obstacle in enumerate(obstacles)):
        route.append((goal.x, goal.y))
    elif any(obstacle.path_and_node_not_within_obstacle(gradient, y_intercept, second_last, goal, i, map_data) for i, obstacle in enumerate(obstacles)):
        print('Unable to find a path')
        return None

    print(f'Route: {route}')

    fig, ax = plt.subplots()

    plot_map_rrt(ax, map_data, start, goal, obstacles)  # Draw the map
    plot_unused_tree(ax, graph, nodes_in_path)
    plot_rrt(ax, route)      # Superimpose the RRT path

    plt.show()

    print('End loop') 

    pass


'''
==============================
The code below here is used to read arguments from the terminal, allowing us to run different parts of your code.
You should not need to modify this
==============================
'''

def main():

    parser = argparse.ArgumentParser(description=" Path planning Assignment for CPA 2024/25")
    parser.add_argument('--rrt', action='store_true')
    parser.add_argument('-test_rrt', action='store_true')
    parser.add_argument('--occupancy', action='store_true')
    parser.add_argument('-test_occupancy', action='store_true')
    parser.add_argument('-file')
    parser.add_argument('-cell_size', type=int)

    args = parser.parse_args()

    if args.occupancy:
        if args.file is None:
            print("Error - Occupancy grid requires a map file to be provided as input with -file <filename>")
            exit()
        else:
            if args.cell_size:
                occupancy_grid(args.file, args.cell_size)
            else:
                occupancy_grid(args.file)

    if args.test_occupancy:
        print("Testing occupancy_grid")
        test_occupancy_grid()

    if args.test_rrt:
        print("Testing RRT")
        test_rrt()
    
    if args.rrt:
        if args.file is None:
            print("Error - RRT requires a map file to be provided as input with -file <filename>")
            exit()
        else:
            rrt(args.file)

if __name__ == "__main__":
    main()
    



