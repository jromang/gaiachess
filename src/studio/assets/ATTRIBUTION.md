# Studio assets

## 3D chess pieces (`pieces3d.bin`)

The Staunton pieces of clarkerubber's Staunton-Pieces (https://github.com/clarkerubber/Staunton-Pieces,
`Source/Staunton/*/*.STL`), simplified and packed into six meshes. MIT license:

    The MIT License (MIT)

    Copyright (c) 2014 clarkerubber

    Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated
    documentation files (the "Software"), to deal in the Software without restriction, including without limitation
    the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to
    permit persons to whom the Software is furnished to do so, subject to the following conditions:

    The above copyright notice and this permission notice shall be included in all copies or substantial portions of
    the Software.

    THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE
    WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR
    COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR
    OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.

## The window icon (`icon.png`)

A knight of the pieces above, drawn by the studio's own renderer (`gaiachess studio
--shot-icon icon.png --shot-height 512 --shot-samples 128`), cut into a rounded square and
reduced to 128 pixels.

## The 3D board's tone mapping (`../board3d/shaders/display.frag`)

AgX, Troy Sobotka's display transform (https://github.com/sobotka/AgX), as Benjamin Wrensch fitted it in his
"Minimal AgX implementation" (https://iolite-engine.com/blog_posts/minimal_agx_implementation), its look changed. MIT
license:

    MIT License

    Copyright (c) 2024 Missing Deadlines (Benjamin Wrensch)

    Permission is hereby granted, free of charge, to any person obtaining a copy
    of this software and associated documentation files (the "Software"), to deal
    in the Software without restriction, including without limitation the rights
    to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
    copies of the Software, and to permit persons to whom the Software is
    furnished to do so, subject to the following conditions:

    The above copyright notice and this permission notice shall be included in all
    copies or substantial portions of the Software.

    THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
    IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
    FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
    AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
    LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
    OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
    SOFTWARE.

    All values used to derive this implementation are sourced from Troy's initial AgX implementation/OCIO config
    file available here: https://github.com/sobotka/AgX

## 2D chess pieces (`cburnett/*.svg`)

Chess pieces by Colin M.L. Burnett ("cburnett" set, from Wikimedia Commons), licensed under the GNU General Public
License, version 2 or later (also distributed under GFDL and BSD terms on Wikimedia Commons), in the version the
lichess project optimized for the web.
