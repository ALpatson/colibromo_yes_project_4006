// Pictures bundled with the app (e.g. assets/images/styles/*.jpg): Metro turns
// each into an image source for <Image>.
declare module "*.jpg" {
  const source: import("react-native").ImageSourcePropType;
  export default source;
}
