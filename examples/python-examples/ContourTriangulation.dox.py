from meshlib import mrmeshpy as mm
from pathlib import Path

# load image; zero threshold keeps black pixels valid, otherwise the iso-lines would be open near them, and only closed contours can be triangulated
dm = mm.loadDistanceMapFromImage("logo.jpg", threshold=0)
pl2 = mm.distanceMapTo2DIsoPolyline(dm, 210) # make iso lines from image
logo_mesh = mm.PlanarTriangulation.triangulateContours(pl2.contours()) # triangulate isolines

mm.saveMesh(logo_mesh, "LogoMesh.ctm")
