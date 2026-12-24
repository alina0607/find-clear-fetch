/* Fix the exposure and the white balance of a USB camera on a Mac, which OpenCV cannot do there.
 *
 * camera_light VENDOR PRODUCT TIME WHITE   TIME in units of 0.1 ms, WHITE in kelvin
 * camera_light VENDOR PRODUCT auto         back to automatic
 *
 * These are the standard requests of the USB video class. The camera forgets them when it is unplugged.
 */
#include <CoreFoundation/CoreFoundation.h>
#include <IOKit/IOCFPlugIn.h>
#include <IOKit/IOKitLib.h>
#include <IOKit/usb/IOUSBLib.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { SET_CURRENT = 0x01, VIDEO_CLASS = 14, CONTROL_SUBCLASS = 1, CLASS_SPECIFIC = 0x24 };
enum { INPUT_TERMINAL = 2, PROCESSING_UNIT = 5, CAMERA_SENSOR = 0x0201 };
enum { EXPOSURE_MODE = 2, EXPOSURE_TIME = 4, WHITE_BALANCE = 0x0A, AUTO_WHITE_BALANCE = 0x0B };
enum { MANUAL = 1, AUTOMATIC = 8 };

typedef struct {
    IOUSBDeviceInterface **device;
    int interface, sensor, processing;
} Camera;

static int number(io_service_t service, CFStringRef name) {
    int value = -1;
    CFNumberRef found = IORegistryEntryCreateCFProperty(service, name, kCFAllocatorDefault, 0);
    if (found) {
        CFNumberGetValue(found, kCFNumberIntType, &value);
        CFRelease(found);
    }
    return value;
}

static io_service_t find(int vendor, int product) {
    io_iterator_t all;
    io_service_t service;
    if (IOServiceGetMatchingServices(kIOMainPortDefault, IOServiceMatching("IOUSBHostDevice"), &all)) return 0;
    while ((service = IOIteratorNext(all))) {
        if (number(service, CFSTR("idVendor")) == vendor && number(service, CFSTR("idProduct")) == product) break;
        IOObjectRelease(service);
    }
    IOObjectRelease(all);
    return service;
}

static int open_camera(io_service_t service, Camera *camera) {
    IOCFPlugInInterface **plugin;
    SInt32 score;
    if (IOCreatePlugInInterfaceForService(service, kIOUSBDeviceUserClientTypeID, kIOCFPlugInInterfaceID, &plugin,
                                          &score))
        return 0;
    (*plugin)->QueryInterface(plugin, CFUUIDGetUUIDBytes(kIOUSBDeviceInterfaceID), (void *)&camera->device);
    (*plugin)->Release(plugin);
    return camera->device != NULL;
}

/* Which parts of the camera take the requests is written in its configuration descriptor. */
static int read_layout(Camera *camera) {
    IOUSBConfigurationDescriptorPtr configuration;
    if ((*camera->device)->GetConfigurationDescriptorPtr(camera->device, 0, &configuration)) return 0;
    const unsigned char *at = (const unsigned char *)configuration, *end = at + configuration->wTotalLength;
    int control = 0;
    for (; at + 6 < end && at[0]; at += at[0]) {
        if (at[1] == kUSBInterfaceDesc) {
            control = at[5] == VIDEO_CLASS && at[6] == CONTROL_SUBCLASS;
            if (control) camera->interface = at[2];
        } else if (control && at[1] == CLASS_SPECIFIC) {
            if (at[2] == INPUT_TERMINAL && (at[4] | at[5] << 8) == CAMERA_SENSOR) camera->sensor = at[3];
            if (at[2] == PROCESSING_UNIT) camera->processing = at[3];
        }
    }
    return camera->interface >= 0 && camera->sensor >= 0 && camera->processing >= 0;
}

static int set(const Camera *camera, int unit, int control, int value, int bytes) {
    IOUSBDevRequest request = {
        .bmRequestType = USBmakebmRequestType(kUSBOut, kUSBClass, kUSBInterface),
        .bRequest = SET_CURRENT,
        .wValue = control << 8,
        .wIndex = unit << 8 | camera->interface,
        .wLength = bytes,
        .pData = &value,
    };
    return (*camera->device)->DeviceRequest(camera->device, &request) == kIOReturnSuccess;
}

int main(int count, char **words) {
    int automatic = count == 4 && !strcmp(words[3], "auto");
    if (count != 5 && !automatic) return fprintf(stderr, "usage: VENDOR PRODUCT (TIME WHITE | auto)\n"), 2;
    Camera camera = {NULL, -1, -1, -1};
    io_service_t service = find(atoi(words[1]), atoi(words[2]));
    if (!service || !open_camera(service, &camera) || !read_layout(&camera))
        return fprintf(stderr, "no such camera\n"), 1;
    int ok = set(&camera, camera.sensor, EXPOSURE_MODE, automatic ? AUTOMATIC : MANUAL, 1);
    ok &= set(&camera, camera.processing, AUTO_WHITE_BALANCE, automatic, 1);
    if (!automatic) {
        ok &= set(&camera, camera.sensor, EXPOSURE_TIME, atoi(words[3]), 4);
        ok &= set(&camera, camera.processing, WHITE_BALANCE, atoi(words[4]), 2);
    }
    (*camera.device)->Release(camera.device);
    return ok ? 0 : (fprintf(stderr, "the camera refused\n"), 1);
}
