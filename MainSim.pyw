import pygame
import random
import numpy as np
from numba import cuda

radius = 4
particlesPerColor = 30000
speedMultiplier = 2.0

borderZone = 80.0
borderForce = 0.45

interactionRadius = 117.364
interactionRadius2 = interactionRadius * interactionRadius
cellSize = interactionRadius

maxForce = 0.1789
friction = 0.9854623

colorRgb = np.array([
    (255, 0,   0),
    (0,   0,   255),
    (0,   255, 0),
    (255, 255, 0)
], dtype=np.uint8)

repelMatrix = np.array([
    [ 0.7, -0.4, -0.2,  0.0],
    [ 0.8,  0.2,  0.6, -0.3],
    [-0.6,  0.6, -0.5,  0.0],
    [ 0.2, -0.4,  0.6,  0.1]
], dtype=np.float32)

'''repelMatrix = np.array([
    [0.9,  0.5, -0.2,  0.6],
    [0.2, -0.6, -0.4,  0.0],
    [0.3, -0.3,  0.4,  0.0],
    [0.0,  0.2,  0.4, -1.0]
], dtype=np.float32)'''

@cuda.jit
def buildGridCuda(posX, posY, cellIndex, grid, cellCounts, cellSize, cellsX, cellsY, maxParticlesPerCell):
    i = cuda.grid(1)
    if i >= posX.size:
        return

    cx = int(posX[i] / cellSize)
    cy = int(posY[i] / cellSize)

    if cx < 0:
        cx = 0
    elif cx >= cellsX:
        cx = cellsX - 1

    if cy < 0:
        cy = 0
    elif cy >= cellsY:
        cy = cellsY - 1

    cid = cx + cy * cellsX
    cellIndex[i] = cid

    slot = cuda.atomic.add(cellCounts, cid, 1)
    if slot < maxParticlesPerCell:
        grid[cid, slot] = i

@cuda.jit
def updateParticlesCuda(posX, posY, velX, velY, col, grid, cellCounts, cellIndex, repelMatrix, width, height, interactionRadius2, maxForce, friction, cellsX, cellsY, maxParticlesPerCell):
    i = cuda.grid(1)
    if i >= posX.size:
        return

    fx = 0.0
    fy = 0.0

    px = posX[i]
    py = posY[i]
    ci = col[i]

    cid = cellIndex[i]
    cx = cid % cellsX
    cy = cid // cellsX

    for gx in (-1, 0, 1):
        nx = cx + gx
        if nx < 0 or nx >= cellsX:
            continue

        for gy in (-1, 0, 1):
            ny = cy + gy
            if ny < 0 or ny >= cellsY:
                continue

            cellId = nx + ny * cellsX
            count = cellCounts[cellId]
            if count > maxParticlesPerCell:
                count = maxParticlesPerCell

            for k in range(count):
                j = grid[cellId, k]
                if j < 0 or j >= posX.size:
                    continue

                dx = posX[j] - px
                dy = posY[j] - py
                d2 = dx * dx + dy * dy

                if d2 <= 1e-6 or d2 > interactionRadius2:
                    continue

                invD = 1.0 / d2
                force = maxForce * repelMatrix[ci, col[j]] * invD
                fx += dx * force
                fy += dy * force

    vx = (velX[i] + fx) * friction
    vy = (velY[i] + fy) * friction

    if px < borderZone:
        vx += (borderZone - px) / borderZone * borderForce
    elif px > width - borderZone:
        vx -= (px - (width - borderZone)) / borderZone * borderForce

    if py < borderZone:
        vy += (borderZone - py) / borderZone * borderForce
    elif py > height - borderZone:
        vy -= (py - (height - borderZone)) / borderZone * borderForce

    px += vx * speedMultiplier
    py += vy * speedMultiplier

    if px < 0.0:
        px += width
    elif px >= width:
        px -= width

    if py < 0.0:
        py += height
    elif py >= height:
        py -= height

    posX[i] = px
    posY[i] = py
    velX[i] = vx
    velY[i] = vy

@cuda.jit
def renderParticlesCuda(posX, posY, col, framebuffer, colorRgb, width, height):
    i = cuda.grid(1)
    if i >= posX.size:
        return

    x = int(posX[i])
    y = int(posY[i])

    if x < 0 or x >= width or y < 0 or y >= height:
        return

    c = col[i]

    cuda.atomic.max(framebuffer, (x, y, 0), int(colorRgb[c, 0]))
    cuda.atomic.max(framebuffer, (x, y, 1), int(colorRgb[c, 1]))
    cuda.atomic.max(framebuffer, (x, y, 2), int(colorRgb[c, 2]))

@cuda.jit
def clearIntArray(arr):
    i = cuda.grid(1)
    if i < arr.size:
        arr[i] = 0

@cuda.jit
def clearFramebufferCuda(framebuffer, width, height):
    x, y = cuda.grid(2)
    if x >= width or y >= height:
        return

    framebuffer[x, y, 0] = 0
    framebuffer[x, y, 1] = 0
    framebuffer[x, y, 2] = 0

def main():
    pygame.init()
    screen = pygame.display.set_mode((0, 0), pygame.FULLSCREEN | pygame.HWSURFACE | pygame.DOUBLEBUF, display=0)
    pygame.display.set_caption("Life Simulator")
    width, height = screen.get_size()
    clock = pygame.time.Clock()

    framebuffer = cuda.pinned_array((width, height, 3), dtype=np.int32)
    dFramebuffer = cuda.to_device(framebuffer)
    dColorRgb = cuda.to_device(colorRgb)

    totalParticles = particlesPerColor * 4

    posX = cuda.pinned_array(totalParticles, np.float32)
    posY = cuda.pinned_array(totalParticles, np.float32)
    velX = cuda.pinned_array(totalParticles, np.float32)
    velY = cuda.pinned_array(totalParticles, np.float32)
    col  = np.zeros(totalParticles, np.int32)

    idx = 0
    for c in range(4):
        for _ in range(particlesPerColor):
            posX[idx] = random.uniform(0, width)
            posY[idx] = random.uniform(0, height)
            velX[idx] = random.uniform(-3, 3)
            velY[idx] = random.uniform(-3, 3)
            col[idx] = c
            idx += 1

    cellsX = int(width // cellSize) + 1
    cellsY = int(height // cellSize) + 1
    maxParticlesPerCell = 128

    grid = np.zeros((cellsX * cellsY, maxParticlesPerCell), np.int32)
    cellCounts = np.zeros(cellsX * cellsY, np.int32)
    cellIndex = np.zeros(totalParticles, np.int32)

    dPosX = cuda.to_device(posX)
    dPosY = cuda.to_device(posY)
    dVelX = cuda.to_device(velX)
    dVelY = cuda.to_device(velY)
    dCol = cuda.to_device(col)
    dGrid = cuda.to_device(grid)
    dCellCounts = cuda.to_device(cellCounts)
    dCellIndex = cuda.to_device(cellIndex)
    dRepelMatrix = cuda.to_device(repelMatrix)

    threads = 512
    blocks = (totalParticles + threads - 1) // threads

    running = True
    while running:
        for e in pygame.event.get():
            if e.type == pygame.QUIT or (
                e.type == pygame.KEYDOWN and e.key == pygame.K_ESCAPE
            ):
                running = False

        threads = 512
        blocksCells = (cellCounts.size + threads - 1) // threads
        clearIntArray[blocksCells, threads](dCellCounts)
        buildGridCuda[blocks, threads](dPosX, dPosY, dCellIndex, dGrid, dCellCounts, cellSize, cellsX, cellsY, maxParticlesPerCell)
        updateParticlesCuda[blocks, threads](dPosX, dPosY, dVelX, dVelY, dCol, dGrid, dCellCounts, dCellIndex, dRepelMatrix, width, height, interactionRadius2, maxForce, friction, cellsX, cellsY, maxParticlesPerCell)

        threads2d = (16, 16)
        blocks2d = ((width + threads2d[0] - 1) // threads2d[0], (height + threads2d[1] - 1) // threads2d[1])
        clearFramebufferCuda[blocks2d, threads2d](dFramebuffer, width, height)
        
        threads1d = 512
        blocks1d = (totalParticles + threads1d - 1) // threads1d
        renderParticlesCuda[blocks1d, threads1d](dPosX, dPosY, dCol, dFramebuffer, dColorRgb, width, height)

        cuda.synchronize()
        dFramebuffer.copy_to_host(framebuffer)
        framebufferUint8 = framebuffer.astype(np.uint8, copy=False)
        pygame.surfarray.blit_array(screen, framebufferUint8)
        pygame.display.flip()
        clock.tick(60)

    pygame.quit()

if __name__ == "__main__":
    main()