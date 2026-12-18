using System;

namespace CupheadRLPlugin.Models.ImageState
{
    public class ImageState
    {
        public byte[] Pixels { get; private set; }
        public int Width { get; private set; }
        public int Height { get; private set; }
        public int Channels { get; private set; }

        public ImageState() : this(128, 128, 3) { }

        public ImageState(int width, int height, int channels = 3)
        {
            Width = width;
            Height = height;
            Channels = channels;
            Pixels = new byte[width * height * channels];
        }

        // Unity's ReadPixels/GetRawTextureData returns rows bottom-to-top; store them top-to-bottom.
        public void Update(byte[] bottomUpRgb)
        {
            if (Channels == 3) UpdateFlipped(bottomUpRgb);
            else UpdateGrayFlipped(bottomUpRgb);
        }

        // RGB24 bottom-up -> 8-bit luminance (ITU-R BT.601 weights), top-down.
        public void UpdateGrayFlipped(byte[] bottomUpRgb)
        {
            int row = Width * 3;
            for (int y = 0; y < Height; y++)
            {
                int src = (Height - 1 - y) * row;
                int dst = y * Width;
                for (int x = 0; x < Width; x++, src += 3)
                    Pixels[dst + x] = (byte)((77 * bottomUpRgb[src] + 150 * bottomUpRgb[src + 1] + 29 * bottomUpRgb[src + 2]) >> 8);
            }
        }

        public void UpdateFlipped(byte[] bottomUp)
        {
            int row = Width * 3;
            for (int y = 0; y < Height; y++)
                Buffer.BlockCopy(bottomUp, (Height - 1 - y) * row, Pixels, y * row, row);
        }
    }
}
