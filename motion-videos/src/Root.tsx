import { Composition, Folder } from "remotion";
import { FPS, HEIGHT, WIDTH } from "./theme";
import { ContinuousBatching } from "./videos/ContinuousBatching";
import { PrefillDecode } from "./videos/PrefillDecode";
import { Roofline } from "./videos/Roofline";

export const RemotionRoot: React.FC = () => {
  return (
    <Folder name="Explainer">
      <Composition
        id="PrefillDecode"
        component={PrefillDecode}
        durationInFrames={840}
        fps={FPS}
        width={WIDTH}
        height={HEIGHT}
      />
      <Composition
        id="Roofline"
        component={Roofline}
        durationInFrames={850}
        fps={FPS}
        width={WIDTH}
        height={HEIGHT}
      />
      <Composition
        id="ContinuousBatching"
        component={ContinuousBatching}
        durationInFrames={850}
        fps={FPS}
        width={WIDTH}
        height={HEIGHT}
      />
    </Folder>
  );
};
